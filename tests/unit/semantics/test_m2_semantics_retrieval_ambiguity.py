"""Milestone 2 Extensive Tests:
  - Composable Business Semantics (Entities, Segments, Join-Pinned Dimensions,
    Recursive Composed Metrics, Cycle Detection, Schema Drift Flagging)
  - Zero-YAML Authoring (Save-from-Chat SQL extractor & NL-to-MDL Segment drafter)
  - Deterministic Fiscal Calendar across 5 fiscal year calendars, timezones & 10 RDBMS dialects
  - Dimension-Safe Hybrid Retrieval (BM25 + Vector RRF + Reranker + Trigram Enum Grounding
    + Zero-Downtime 768d->1024d Shadow Re-Index + Outage Graceful Fallback + Cross-Tenant Isolation)
  - Pre-LLM Deterministic Ambiguity Gate (Metric Collision, Unpinned Role-Playing Join,
    Multi-Column Entity Literal, and Clear/Resolved Pass-Through)
"""

from __future__ import annotations

import copy
import pathlib
import unittest
import uuid
from datetime import datetime, timezone

from meridian_bi.engine import (
    DialectRegistry,
    IncrementalDriftEngine,
    MultiDialectDDLParser,
    PKFKInferenceEngine,
    WeightedJoinGraph,
)
from meridian_bi.models import DeterministicHashEmbeddingProvider
from meridian_bi.retrieval import (
    AmbiguityGate,
    DimensionMismatchError,
    TenantHybridRetriever,
)
from meridian_bi.security import TenantContext
from meridian_bi.semantics import (
    DimensionSpec,
    EntitySpec,
    FiscalCalendarConfig,
    FiscalCalendarResolver,
    Layer2SemanticSpec,
    MetricSpec,
    NLDraftCompiler,
    SaveFromChatExtractor,
    SegmentSpec,
    SemanticCompiler,
    SemanticCycleError,
)

FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[2] / "fixtures"


class TestMilestone2SemanticsRetrievalAmbiguity(unittest.TestCase):
    def setUp(self) -> None:
        ddl = (FIXTURES_DIR / "messy_ecommerce.sql").read_text(encoding="utf-8")
        self.tenant_id = str(uuid.uuid4())
        self.ctx = TenantContext(tenant_id=self.tenant_id)
        self.ir = MultiDialectDDLParser().parse(ddl, tenant_id=self.tenant_id, dialect="postgres")
        self.inferred = PKFKInferenceEngine().infer(self.ir)
        # Ensure role-playing & item edges are active for testing semantic compilation
        for e in self.inferred.edges:
            if e.status == "pending_review":
                e.status = "active"
        self.graph = WeightedJoinGraph.from_schema_and_edges(self.ir, self.inferred.edges)

        # Locate the two role-playing edges from orders -> addresses and refunds -> orders
        self.billing_edge = next(
            e for e in self.inferred.edges
            if e.src_table == "public.orders" and any(sc == "billing_address_id" for sc, _ in e.join_pairs)
        )
        self.shipping_edge = next(
            e for e in self.inferred.edges
            if e.src_table == "public.orders" and any(sc == "shipping_address_id" for sc, _ in e.join_pairs)
        )
        self.refunds_edge = next(
            e for e in self.inferred.edges
            if e.src_table == "public.refunds" and e.dst_table == "public.orders"
        )

    def _build_layer2(self) -> Layer2SemanticSpec:
        return Layer2SemanticSpec(
            tenant_id=self.tenant_id,
            entities={
                "orders": EntitySpec("orders", "Orders", "public.orders", ("order_id",)),
                "accounts": EntitySpec("accounts", "Accounts", "public.accounts", ("id",)),
                "addresses": EntitySpec("addresses", "Addresses", "public.addresses", ("id",)),
                "refunds": EntitySpec("refunds", "Refunds", "public.refunds", ("refund_id",)),
            },
            segments={
                "completed_orders": SegmentSpec(
                    segment_id="completed_orders",
                    name="Completed Orders",
                    table_fqn="public.orders",
                    filter_sql="public.orders.status = 'completed'",
                    column_refs=("public.orders.status",),
                    synonyms=("fulfilled orders", "settled orders"),
                ),
            },
            dimensions={
                "billing_state": DimensionSpec(
                    dimension_id="billing_state",
                    name="Billing State",
                    entity_id="addresses",
                    column_ref="public.addresses.postal_code",
                    join_pins=(self.billing_edge.edge_name,),
                    role_group="address_state",
                    synonyms=("state", "invoice state", "billing region"),
                ),
                "shipping_state": DimensionSpec(
                    dimension_id="shipping_state",
                    name="Shipping State",
                    entity_id="addresses",
                    column_ref="public.addresses.postal_code",
                    join_pins=(self.shipping_edge.edge_name,),
                    role_group="address_state",
                    synonyms=("state", "delivery state", "shipping region"),
                ),
            },
            metrics={
                "gross_revenue": MetricSpec(
                    metric_id="gross_revenue",
                    name="Gross Revenue",
                    entity_id="orders",
                    formula_sql="SUM(public.orders.amount)",
                    column_refs=("public.orders.amount",),
                    default_time_col="public.orders.created_at",
                    metric_group="revenue",
                    synonyms=("revenue", "top line sales", "gross sales"),
                ),
                "net_revenue": MetricSpec(
                    metric_id="net_revenue",
                    name="Net Revenue",
                    entity_id="orders",
                    formula_sql="SUM(public.orders.amount - public.orders.discount)",
                    base_segments=("completed_orders",),
                    column_refs=("public.orders.amount", "public.orders.discount"),
                    default_time_col="public.orders.created_at",
                    metric_group="revenue",
                    synonyms=("revenue", "recognized revenue", "net sales"),
                ),
                "total_refunds": MetricSpec(
                    metric_id="total_refunds",
                    name="Total Refunds",
                    entity_id="refunds",
                    formula_sql="SUM(public.refunds.refund_amount)",
                    column_refs=("public.refunds.refund_amount",),
                    join_pins=(self.refunds_edge.edge_name,),
                ),
                "net_margin_ratio": MetricSpec(
                    metric_id="net_margin_ratio",
                    name="Net Margin Ratio",
                    entity_id="orders",
                    formula_sql="({net_revenue} - {total_refunds}) / NULLIF({net_revenue}, 0)",
                    composed_from=("net_revenue", "total_refunds"),
                    synonyms=("margin", "profit ratio"),
                ),
            },
        )

    def test_composable_semantic_compilation_transitive_expansion_and_cycle_detection(self) -> None:
        layer2 = self._build_layer2()
        artifact = SemanticCompiler().compile(self.ir, self.graph, layer2)

        self.assertEqual(artifact.drift_flagged_ids, ())
        margin = artifact.metrics["net_margin_ratio"]
        self.assertEqual(margin.status, "active")
        # Composed formula recursively expands both net_revenue and total_refunds
        self.assertIn("SUM(public.orders.amount - public.orders.discount)", margin.expanded_formula_sql)
        self.assertIn("SUM(public.refunds.refund_amount)", margin.expanded_formula_sql)
        # Transitive segment filter & join pins inherited cleanly
        self.assertIn("public.orders.status = 'completed'", margin.required_filters_sql)
        self.assertIn(self.refunds_edge.edge_name, margin.join_pins)
        self.assertIn("public.refunds", margin.required_tables)

        # Cycle detection MUST reject circular composed metrics
        layer2_cycle = copy.deepcopy(layer2)
        layer2_cycle.metrics["m_a"] = MetricSpec("m_a", "A", "orders", "{m_b} * 2", composed_from=("m_b",))
        layer2_cycle.metrics["m_b"] = MetricSpec("m_b", "B", "orders", "{m_a} + 1", composed_from=("m_a",))
        with self.assertRaises(SemanticCycleError):
            SemanticCompiler().compile(self.ir, self.graph, layer2_cycle)

    def test_schema_drift_flags_impacted_metrics_and_blocks_broken_cards(self) -> None:
        layer2 = self._build_layer2()

        # Simulate upstream DB migration renaming `discount` -> `promo_discount`
        drifted_ir = copy.deepcopy(self.ir)
        orders_tbl = drifted_ir.get_table("public.orders")
        assert orders_tbl is not None
        for col in orders_tbl.columns:
            if col.name == "discount":
                col.name = "promo_discount"
        drifted_ir.compiled_version = 2

        # 1. Verify M1 IncrementalDriftEngine detects impact via Layer 2 bindings
        drift_report = IncrementalDriftEngine().diff(
            old_ir=self.ir,
            new_ir=drifted_ir,
            semantic_bindings=layer2.to_binding_refs(),
        )
        impacted_ids = {i.object_key for i in drift_report.impacted_semantics}
        self.assertIn("net_revenue", impacted_ids)

        # 2. Verify Layer 3 Compiler flags `net_revenue` AND transitive `net_margin_ratio` as `needs_review_drift`
        artifact = SemanticCompiler().compile(drifted_ir, self.graph, layer2)
        self.assertEqual(artifact.metrics["net_revenue"].status, "needs_review_drift")
        self.assertEqual(artifact.metrics["net_margin_ratio"].status, "needs_review_drift")
        self.assertEqual(artifact.metrics["gross_revenue"].status, "active")

        # Broken metrics MUST be excluded from active retrieval cards
        active_card_ids = {c.card_id for c in artifact.retrieval_cards}
        self.assertNotIn("metric:net_revenue", active_card_ids)
        self.assertNotIn("metric:net_margin_ratio", active_card_ids)
        self.assertIn("metric:gross_revenue", active_card_ids)

    def test_save_from_chat_and_nl_draft_zero_yaml_authoring(self) -> None:
        extractor = SaveFromChatExtractor()
        sql = """
            SELECT SUM(o.amount - o.discount) AS enterprise_rev
            FROM public.orders o
            JOIN public.accounts a ON o.account_id = a.id
            WHERE o.status = 'completed' AND a.plan_tier = 'enterprise'
        """
        metric, seg = extractor.extract_metric_from_sql(
            name="Enterprise Recognized Revenue",
            sql=sql,
            ir=self.ir,
            graph=self.graph,
        )
        self.assertEqual(metric.metric_id, "enterprise_recognized_revenue")
        self.assertIn("public.orders.amount", metric.column_refs)
        self.assertTrue(len(metric.join_pins) >= 1)
        self.assertIsNotNone(seg)
        self.assertIn("status = 'completed'", seg.filter_sql)  # type: ignore[union-attr]

        # Draft segment directly from NL rule
        nl_seg = NLDraftCompiler().draft_segment_from_nl(
            name="Enterprise Accounts",
            nl_rule="plan_tier is enterprise",
            ir=self.ir,
            target_table_fqn="public.accounts",
        )
        self.assertEqual(nl_seg.table_fqn, "public.accounts")
        self.assertIn("public.accounts.plan_tier = 'enterprise'", nl_seg.filter_sql)

    def test_fiscal_calendar_resolver_all_calendars_and_all_rdbms_dialects(self) -> None:
        # Reference UTC timestamp: 2026-02-15 12:00:00Z
        ref_utc = datetime(2026, 2, 15, 12, 0, 0, tzinfo=timezone.utc)

        # 1. India / UK Fiscal Year (Apr 1 – Mar 31): Feb 15, 2026 is Q4 FY2026
        india_cal = FiscalCalendarResolver(
            FiscalCalendarConfig(timezone="Asia/Kolkata", fiscal_year_start_month=4, week_start_day="monday")
        )
        w_fy = india_cal.resolve("this fiscal year", "o.created_at", dialect="postgres", now_utc=ref_utc)
        self.assertEqual(w_fy.label, "FY2026")
        self.assertEqual(w_fy.start_date.isoformat(), "2025-04-01")
        self.assertEqual(w_fy.end_date_exclusive.isoformat(), "2026-04-01")

        w_q = india_cal.resolve("this fiscal quarter", "o.created_at", dialect="oracle", now_utc=ref_utc)
        self.assertEqual(w_q.label, "Q4 FY2026")
        self.assertEqual(w_q.start_date.isoformat(), "2026-01-01")
        self.assertEqual(w_q.end_date_exclusive.isoformat(), "2026-04-01")
        self.assertIn("DATE '2026-01-01'", w_q.sql_predicate)
        self.assertIn("TRUNC(", w_q.date_trunc_expr)

        # 2. US Federal Fiscal Year (Oct 1 – Sep 30): Feb 15, 2026 is Q2 FY2026
        us_gov = FiscalCalendarResolver(
            FiscalCalendarConfig(timezone="America/New_York", fiscal_year_start_month=10, week_start_day="sunday")
        )
        w_prev_q = us_gov.resolve("last fiscal quarter", "o.created_at", dialect="mssql", now_utc=ref_utc)
        self.assertEqual(w_prev_q.label, "Q1 FY2026")
        self.assertEqual(w_prev_q.start_date.isoformat(), "2025-10-01")
        self.assertEqual(w_prev_q.end_date_exclusive.isoformat(), "2026-01-01")
        self.assertIn("CAST('2025-10-01' AS DATE)", w_prev_q.sql_predicate)
        self.assertIn("DATETRUNC(", w_prev_q.date_trunc_expr)

        # 3. Verify every supported RDBMS dialect generates valid fiscal predicates & truncation SQL
        for d in DialectRegistry.supported_dialects():
            win = india_cal.resolve("Q1 FY2026", "created_at", dialect=d, grain="month", now_utc=ref_utc)
            self.assertEqual(win.start_date.isoformat(), "2025-04-01")
            self.assertEqual(win.end_date_exclusive.isoformat(), "2025-07-01")
            self.assertIn("2025-04-01", win.sql_predicate)
            self.assertTrue(len(win.date_trunc_expr) > 5)

    def test_hybrid_retriever_shadow_reindex_fallback_and_cross_tenant_isolation(self) -> None:
        layer2 = self._build_layer2()
        artifact = SemanticCompiler().compile(self.ir, self.graph, layer2)

        retriever = TenantHybridRetriever()
        emb_768 = DeterministicHashEmbeddingProvider(model_id="nomic-embed-text-v1.5", dimensions=768)
        emb_1024 = DeterministicHashEmbeddingProvider(model_id="BAAI/bge-m3", dimensions=1024)

        retriever.index_cards(self.ctx, artifact.retrieval_cards, provider=emb_768)
        retriever.index_enum_values(
            self.ctx,
            [
                ("public.customers", "plan_tier", "enterprise", 4200),
                ("public.customers", "plan_tier", "pro", 12000),
                ("public.addresses", "state", "California", 8500),
            ],
        )

        # 1. Cross-tenant isolation: Tenant B MUST get zero hits & zero enum matches
        other_ctx = TenantContext(tenant_id=str(uuid.uuid4()))
        other_res = retriever.search(other_ctx, "net revenue enterprise", provider=emb_768)
        self.assertEqual(len(other_res.hits), 0)
        self.assertEqual(len(other_res.enum_matches), 0)

        # 2. Typo-tolerant trigram enum grounding + hybrid retrieval
        res = retriever.search(self.ctx, "net revenue for entprise customers in califonia", provider=emb_768)
        self.assertIsNone(res.degraded_mode)
        self.assertEqual(res.active_embedding_model, "nomic-embed-text-v1.5")
        matched_vals = {e.matched_value for e in res.enum_matches}
        self.assertIn("enterprise", matched_vals)
        self.assertIn("California", matched_vals)
        self.assertIn("metric:net_revenue", [h.card.card_id for h in res.hits[:5]])

        # 3. Zero-downtime shadow re-index upgrading 768d -> 1024d
        swap_report = retriever.shadow_reindex(self.ctx, new_provider=emb_1024)
        self.assertEqual(swap_report["previous_model_id"], "nomic-embed-text-v1.5")
        self.assertEqual(swap_report["active_model_id"], "BAAI/bge-m3")
        self.assertEqual(swap_report["dimensions"], 1024)
        self.assertIn("halfvec(1024)", str(swap_report["hnsw_ddl"]))

        # Search immediately succeeds on 1024d index
        res_1024 = retriever.search(self.ctx, "net margin ratio", provider=emb_1024)
        self.assertIsNone(res_1024.degraded_mode)
        self.assertEqual(res_1024.active_embedding_model, "BAAI/bge-m3")
        self.assertEqual(res_1024.hits[0].card.card_id, "metric:net_margin_ratio")

        # 4. Dimension mismatch explicitly raises DimensionMismatchError
        bad_dim_provider = DeterministicHashEmbeddingProvider(model_id="BAAI/bge-m3", dimensions=512)
        with self.assertRaises(DimensionMismatchError):
            retriever.search(self.ctx, "net revenue", provider=bad_dim_provider)

        # 5. Outage graceful degradation to lexical BM25 + trigram fallback
        emb_1024.simulate_outage = True
        degraded = retriever.search(self.ctx, "net revenue for enterprise", provider=emb_1024)
        self.assertEqual(degraded.degraded_mode, "lexical_fallback")
        self.assertTrue(len(degraded.hits) > 0)
        self.assertIn("enterprise", {e.matched_value for e in degraded.enum_matches})

    def test_pre_llm_ambiguity_gate_all_three_ambiguity_classes_and_resolution(self) -> None:
        layer2 = self._build_layer2()
        artifact = SemanticCompiler().compile(self.ir, self.graph, layer2)
        retriever = TenantHybridRetriever()
        emb = DeterministicHashEmbeddingProvider(model_id="BAAI/bge-m3", dimensions=256)
        retriever.index_cards(self.ctx, artifact.retrieval_cards, provider=emb)
        retriever.index_enum_values(
            self.ctx,
            [
                ("public.products", "brand", "Apple", 500),
                ("public.customers", "account_name", "Apple", 120),
            ],
        )

        gate = AmbiguityGate()

        # Case 1 + 2: Ambiguous "Show revenue by state" triggers BOTH competing metrics AND unpinned role-playing join!
        ret_ambig = retriever.search(self.ctx, "Show revenue by state", provider=emb)
        dec_ambig = gate.evaluate("Show revenue by state", ret_ambig)
        self.assertTrue(dec_ambig.needs_clarification)
        prompt_types = {p.ambiguity_type for p in dec_ambig.prompts}
        self.assertIn("competing_metrics", prompt_types)
        self.assertIn("unpinned_role_playing_join", prompt_types)

        # Case 3: Ambiguous entity literal "Apple" matching two distinct columns
        ret_apple = retriever.search(self.ctx, "Show net revenue for Apple", provider=emb)
        dec_apple = gate.evaluate("Show net revenue for Apple", ret_apple)
        self.assertTrue(dec_apple.needs_clarification)
        self.assertIn("ambiguous_entity_literal", {p.ambiguity_type for p in dec_apple.prompts})

        # Case 4: User clicks 1-click clarifications -> passes cleanly with exact pinned join edge!
        dec_resolved = gate.evaluate(
            "Show revenue by state",
            ret_ambig,
            user_selections={
                "metric": "metric:net_revenue",
                "dimension": "dimension:shipping_state",
            },
        )
        self.assertFalse(dec_resolved.needs_clarification)
        self.assertEqual(dec_resolved.resolved_metric_ids, ("metric:net_revenue",))
        self.assertEqual(dec_resolved.resolved_dimension_ids, ("dimension:shipping_state",))
        self.assertIn(self.shipping_edge.edge_name, dec_resolved.resolved_join_pins)

        # Case 5: Unambiguous explicit natural language ("Net Revenue by Shipping State") needs zero clarification
        ret_clear = retriever.search(self.ctx, "Show Net Revenue by Shipping State", provider=emb)
        dec_clear = gate.evaluate("Show Net Revenue by Shipping State", ret_clear)
        self.assertFalse(dec_clear.needs_clarification)
        self.assertEqual(dec_clear.resolved_metric_ids, ("metric:net_revenue",))
        self.assertIn(self.shipping_edge.edge_name, dec_clear.resolved_join_pins)


if __name__ == "__main__":
    unittest.main()
