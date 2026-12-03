"""Milestone 3 (M-H3) Deterministic Verification Suite:
  - ComposableMDLCompiler: recursive metric expansion, cycle detection, PII deny stripping,
    auto-inferred role_group & metric_group, Channel 4 Golden SQL card emission
  - Column-rename schema drift detection across all 5 Layer 2 object kinds + broken-card blocking
  - FourChannelHybridRetriever: pgvector + BM25/synonym + pg_trgm enums + Golden SQL (>= 0.75),
    768d -> 1024d zero-downtime shadow_reindex, DimensionMismatchError, outage fallback, tenant isolation
  - DeterministicAmbiguityGate: competing metrics, semantic & graph-level unpinned role joins,
    multi-column AND same-column multi-value entity literals, learned default preferences
"""

from __future__ import annotations

import copy
import unittest

from meridian_bi.join_graph import SteinerJoinGraph
from meridian_bi.models.registry import DeterministicHashEmbeddingProvider
from meridian_bi.schema_ir import (
    CanonicalSchemaIR,
    ColumnIR,
    ColumnStats,
    EdgeSource,
    EnumValueStat,
    GovernanceState,
    JoinPair,
    RelationshipEdge,
    TableIR,
    TypeFamily,
)
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantic_layer import (
    ComposableMDL,
    ComposableMDLCompiler,
    DeterministicAmbiguityGate,
    DimensionMismatchError,
    DimensionSpec,
    EntitySpec,
    FiscalCalendarModel,
    FourChannelHybridRetriever,
    GoldenSQLSpec,
    MetricSpec,
    PIIPolicyModel,
    SegmentSpec,
    SemanticCycleError,
    detect_mdl_drift,
)


class _BrokenEmbeddingProvider(DeterministicHashEmbeddingProvider):
    def embed_query(self, query: str) -> list[float]:
        raise RuntimeError("Embedding endpoint timed out")


class _WrongDimQueryProvider(DeterministicHashEmbeddingProvider):
    def __init__(self, model_id: str, wrong_dim: int) -> None:
        super().__init__(model_id=model_id, dimensions=wrong_dim)


def _build_fixture() -> tuple[CanonicalSchemaIR, SteinerJoinGraph, ComposableMDL]:
    ir = CanonicalSchemaIR(
        tenant_id="11111111-1111-4111-8111-111111111111",
        connection_id="conn-1",
        schema_version=2,
        tables={
            "public.orders": TableIR(
                schema_name="public",
                table_name="orders",
                table_role="fact",
                row_count_est=1000,
                explicit_pks=[["order_id"]],
                columns={
                    "order_id": ColumnIR(name="order_id", raw_type="bigint", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "customer_id": ColumnIR(name="customer_id", raw_type="bigint", type_family=TypeFamily.INT, nullable=False),
                    "billing_address_id": ColumnIR(name="billing_address_id", raw_type="bigint", type_family=TypeFamily.INT),
                    "shipping_address_id": ColumnIR(name="shipping_address_id", raw_type="bigint", type_family=TypeFamily.INT),
                    "status": ColumnIR(
                        name="status",
                        raw_type="varchar(32)",
                        type_family=TypeFamily.STRING,
                        stats=ColumnStats(
                            enum_values=[
                                EnumValueStat(value="completed", frequency_ratio=0.8),
                                EnumValueStat(value="refunded", frequency_ratio=0.1),
                            ]
                        ),
                    ),
                    "gross_amount": ColumnIR(name="gross_amount", raw_type="numeric(12,2)", type_family=TypeFamily.DECIMAL),
                    "net_amount": ColumnIR(name="net_amount", raw_type="numeric(12,2)", type_family=TypeFamily.DECIMAL),
                    "created_at": ColumnIR(name="created_at", raw_type="timestamptz", type_family=TypeFamily.TIMESTAMP),
                },
            ),
            "public.addresses": TableIR(
                schema_name="public",
                table_name="addresses",
                table_role="dimension",
                row_count_est=500,
                explicit_pks=[["id"]],
                columns={
                    "id": ColumnIR(name="id", raw_type="bigint", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "state": ColumnIR(name="state", raw_type="varchar(16)", type_family=TypeFamily.STRING),
                },
            ),
            "public.customers": TableIR(
                schema_name="public",
                table_name="customers",
                table_role="dimension",
                row_count_est=300,
                explicit_pks=[["id"]],
                columns={
                    "id": ColumnIR(name="id", raw_type="bigint", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "name": ColumnIR(
                        name="name",
                        raw_type="varchar(128)",
                        type_family=TypeFamily.STRING,
                        stats=ColumnStats(
                            enum_values=[
                                EnumValueStat(value="Apple", frequency_ratio=0.05),
                                EnumValueStat(value="Apex Corp", frequency_ratio=0.04),
                                EnumValueStat(value="Apex Labs", frequency_ratio=0.03),
                                EnumValueStat(value="Apex Logistics", frequency_ratio=0.02),
                            ]
                        ),
                    ),
                    "tax_id": ColumnIR(name="tax_id", raw_type="varchar(32)", type_family=TypeFamily.STRING, is_pii_candidate=True),
                },
            ),
            "public.products": TableIR(
                schema_name="public",
                table_name="products",
                table_role="dimension",
                row_count_est=200,
                explicit_pks=[["id"]],
                columns={
                    "id": ColumnIR(name="id", raw_type="bigint", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "brand": ColumnIR(
                        name="brand",
                        raw_type="varchar(64)",
                        type_family=TypeFamily.STRING,
                        stats=ColumnStats(
                            enum_values=[EnumValueStat(value="Apple", frequency_ratio=0.25)]
                        ),
                    ),
                },
            ),
        },
    )
    for t in ir.tables.values():
        t.compute_fingerprint()

    edges = [
        RelationshipEdge(
            edge_id="e_ship",
            edge_name="orders_to_shipping_address",
            source_table="public.orders",
            target_table="public.addresses",
            join_pairs=[JoinPair(src_col="shipping_address_id", dst_col="id")],
            cardinality="N:1",
            role_alias="shipping_address",
            source=EdgeSource.INFERRED,
            confidence=0.94,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.50,
        ),
        RelationshipEdge(
            edge_id="e_bill",
            edge_name="orders_to_billing_address",
            source_table="public.orders",
            target_table="public.addresses",
            join_pairs=[JoinPair(src_col="billing_address_id", dst_col="id")],
            cardinality="N:1",
            role_alias="billing_address",
            source=EdgeSource.INFERRED,
            confidence=0.94,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.50,
        ),
        RelationshipEdge(
            edge_id="e_cust",
            edge_name="orders_to_customers",
            source_table="public.orders",
            target_table="public.customers",
            join_pairs=[JoinPair(src_col="customer_id", dst_col="id")],
            cardinality="N:1",
            source=EdgeSource.EXPLICIT,
            confidence=1.0,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.10,
        ),
    ]
    graph = SteinerJoinGraph.from_schema_and_edges(ir, edges)

    mdl = ComposableMDL(
        tenant_id="11111111-1111-4111-8111-111111111111",
        fiscal_calendar=FiscalCalendarModel(fiscal_year_start_month=4, timezone="UTC"),
        pii_policies=[
            PIIPolicyModel(
                column_ref="public.customers.tax_id",
                classification="financial",
                action="deny",
            )
        ],
        entities={
            "orders": EntitySpec(
                entity_id="orders",
                display_name="Orders",
                base_table="public.orders",
                primary_key_cols=["order_id"],
                default_time_column="created_at",
                synonyms=["purchase", "booking"],
            ),
        },
        segments={
            "completed_orders": SegmentSpec(
                segment_id="completed_orders",
                display_name="Completed Orders",
                entity_id="orders",
                filter_sql="public.orders.status = 'completed'",
                column_refs=["public.orders.status"],
                synonyms=["booked orders"],
            ),
        },
        dimensions={
            "shipping_state": DimensionSpec(
                dimension_id="shipping_state",
                display_name="Shipping State",
                entity_id="orders",
                expression_sql="public.addresses.state",
                column_refs=["public.addresses.state"],
                join_pins=["orders_to_shipping_address"],
                synonyms=["delivery state", "state"],
            ),
            "billing_state": DimensionSpec(
                dimension_id="billing_state",
                display_name="Billing State",
                entity_id="orders",
                expression_sql="public.addresses.state",
                column_refs=["public.addresses.state"],
                join_pins=["orders_to_billing_address"],
                synonyms=["invoice state", "state"],
            ),
        },
        metrics={
            "gross_revenue": MetricSpec(
                metric_id="gross_revenue",
                display_name="Gross Revenue",
                entity_id="orders",
                expression_sql="SUM(public.orders.gross_amount)",
                column_refs=["public.orders.gross_amount"],
                base_segments=["completed_orders"],
                synonyms=["revenue", "sales"],
                aggregation_kind="sum",
            ),
            "net_revenue": MetricSpec(
                metric_id="net_revenue",
                display_name="Net Revenue",
                entity_id="orders",
                expression_sql="SUM(public.orders.net_amount)",
                column_refs=["public.orders.net_amount"],
                base_segments=["completed_orders"],
                synonyms=["revenue", "net sales"],
                aggregation_kind="sum",
            ),
            "completed_order_count": MetricSpec(
                metric_id="completed_order_count",
                display_name="Completed Order Count",
                entity_id="orders",
                expression_sql="COUNT(public.orders.order_id)",
                column_refs=["public.orders.order_id"],
                base_segments=["completed_orders"],
                aggregation_kind="count",
            ),
            "aov": MetricSpec(
                metric_id="aov",
                display_name="Average Order Value",
                entity_id="orders",
                expression_sql="{net_revenue} / NULLIF({completed_order_count}, 0)",
                composed_from=["net_revenue", "completed_order_count"],
                synonyms=["basket size"],
                aggregation_kind="ratio",
            ),
        },
        golden_sqls={
            "q_rev_ship_state": GoldenSQLSpec(
                golden_id="q_rev_ship_state",
                question="Show net revenue by shipping state",
                sql="SELECT a.state, SUM(o.net_amount) FROM public.orders o JOIN public.addresses a ON o.shipping_address_id = a.id WHERE o.status = 'completed' GROUP BY 1",
                tables_used=["public.orders", "public.addresses"],
                column_refs=["public.orders.net_amount", "public.orders.status", "public.addresses.state"],
                join_pins=["orders_to_shipping_address"],
            ),
        },
    )
    return ir, graph, mdl


class TestM3CompilerAndDrift(unittest.TestCase):
    def test_compiler_expansion_pii_stripping_auto_groups_and_cycle_guard(self) -> None:
        ir, graph, mdl = _build_fixture()
        compiler = ComposableMDLCompiler()
        artifact = compiler.compile(ir, graph, mdl)

        self.assertEqual(artifact.drift_flagged_ids, [])
        # Transitive metric expansion on AOV
        aov = artifact.metrics["aov"]
        self.assertEqual(aov.status, "active")
        self.assertIn("SUM(public.orders.net_amount)", aov.expanded_formula_sql)
        self.assertIn("COUNT(public.orders.order_id)", aov.expanded_formula_sql)
        self.assertEqual(aov.required_filters_sql, ["public.orders.status = 'completed'"])
        self.assertEqual(set(aov.composed_dependencies), {"net_revenue", "completed_order_count"})

        # Auto-inferred role_group & metric_group
        self.assertEqual(
            artifact.dimensions["shipping_state"].role_group,
            artifact.dimensions["billing_state"].role_group,
        )
        self.assertIsNotNone(artifact.dimensions["shipping_state"].role_group)
        self.assertEqual(
            artifact.metrics["gross_revenue"].metric_group,
            artifact.metrics["net_revenue"].metric_group,
        )
        self.assertEqual(artifact.metrics["gross_revenue"].metric_group, "revenue")

        # PII deny column stripped from Table RetrievalCard
        cust_card = next(c for c in artifact.retrieval_cards if c.card_id == "table:public.customers")
        self.assertNotIn("tax_id", cust_card.text)
        self.assertNotIn("public.customers.tax_id", cust_card.column_refs)

        # Channel 4 Golden SQL card emitted separately
        self.assertEqual(len(artifact.golden_sql_cards), 1)
        self.assertEqual(artifact.golden_sql_cards[0].object_type, "golden_sql")

        # Circular metric dependency raises SemanticCycleError
        cyclic_mdl = copy.deepcopy(mdl)
        cyclic_mdl.metrics["cycle_a"] = MetricSpec(
            metric_id="cycle_a",
            display_name="Cycle A",
            entity_id="orders",
            expression_sql="{cycle_b} + 1",
            composed_from=["cycle_b"],
        )
        cyclic_mdl.metrics["cycle_b"] = MetricSpec(
            metric_id="cycle_b",
            display_name="Cycle B",
            entity_id="orders",
            expression_sql="{cycle_a} + 1",
            composed_from=["cycle_a"],
        )
        with self.assertRaises(SemanticCycleError):
            compiler.compile(ir, graph, cyclic_mdl)

    def test_column_rename_drift_flags_all_impacted_objects_and_blocks_cards(self) -> None:
        old_ir, graph, mdl = _build_fixture()
        new_ir = copy.deepcopy(old_ir)
        orders_cols = new_ir.tables["public.orders"].columns
        del orders_cols["net_amount"]
        orders_cols["net_total_amount"] = ColumnIR(
            name="net_total_amount",
            raw_type="numeric(12,2)",
            type_family=TypeFamily.DECIMAL,
        )
        new_ir.tables["public.orders"].compute_fingerprint()

        drift = detect_mdl_drift(old_ir, new_ir, mdl, active_edges=graph.edges)
        self.assertTrue(drift.has_drift)
        self.assertIn("public.orders.net_amount", drift.dropped_columns)
        impacted_ids = {(i.object_kind, i.object_id): i for i in drift.impacted_semantics}
        self.assertIn(("metric", "net_revenue"), impacted_ids)
        self.assertIn(("golden_sql", "q_rev_ship_state"), impacted_ids)
        self.assertIn("public.orders.net_total_amount", impacted_ids[("metric", "net_revenue")].reason)

        # Compiler marks net_revenue, composed aov, and golden_sql as needs_review_drift & strips cards
        artifact = ComposableMDLCompiler().compile(new_ir, graph, mdl)
        self.assertEqual(artifact.metrics["net_revenue"].status, "needs_review_drift")
        self.assertEqual(artifact.metrics["aov"].status, "needs_review_drift")
        self.assertEqual(artifact.golden_sqls["q_rev_ship_state"].status, "needs_review_drift")
        active_card_ids = {c.card_id for c in artifact.retrieval_cards}
        self.assertNotIn("metric:net_revenue", active_card_ids)
        self.assertNotIn("metric:aov", active_card_ids)
        self.assertEqual(artifact.golden_sql_cards, [])


class TestM3FourChannelRetrievalAndAmbiguityGate(unittest.TestCase):
    def test_four_channel_retrieval_shadow_reindex_fallback_and_isolation(self) -> None:
        ir, graph, mdl = _build_fixture()
        artifact = ComposableMDLCompiler().compile(ir, graph, mdl)
        retriever = FourChannelHybridRetriever(golden_cosine_floor=0.75)

        ctx_a = TenantContext(tenant_id="11111111-1111-4111-8111-111111111111")
        ctx_b = TenantContext(tenant_id="22222222-2222-4222-8222-222222222222")
        p768 = DeterministicHashEmbeddingProvider(model_id="nomic-embed-v1.5", dimensions=768)
        p1024 = DeterministicHashEmbeddingProvider(model_id="bge-m3", dimensions=1024)

        stats = retriever.index_compiled_artifact(ctx_a, artifact, schema_ir=ir, provider=p768)
        self.assertGreater(stats["cards_indexed"], 5)
        self.assertEqual(stats["golden_cards_indexed"], 1)
        self.assertGreater(stats["enum_values_indexed"], 3)

        # Exact query hits Channel 4 Golden SQL with high cosine >= 0.75
        res = retriever.search(ctx_a, "Show net revenue by shipping state", provider=p768)
        self.assertIsNone(res.degraded_mode)
        self.assertEqual(res.active_embedding_model, "nomic-embed-v1.5")
        self.assertEqual(len(res.golden_sql_hits), 1)
        self.assertEqual(res.golden_sql_hits[0].golden_id, "q_rev_ship_state")
        self.assertGreaterEqual(res.golden_sql_hits[0].similarity, 0.75)

        # Zero-downtime shadow re-index 768d -> 1024d
        swap = retriever.shadow_reindex(ctx_a, p1024)
        self.assertEqual(swap["previous_model_id"], "nomic-embed-v1.5")
        self.assertEqual(swap["active_model_id"], "bge-m3")
        self.assertIn("halfvec(1024)", swap["hnsw_ddl"])

        # Mismatched query dim raises DimensionMismatchError
        bad_dim = _WrongDimQueryProvider(model_id="bge-m3", wrong_dim=768)
        with self.assertRaises(DimensionMismatchError):
            retriever.search(ctx_a, "net revenue", provider=bad_dim)

        # Embedding outage degrades gracefully to BM25 + exact synonym + trigram + lexical Golden SQL
        broken = _BrokenEmbeddingProvider(model_id="bge-m3", dimensions=1024)
        degraded = retriever.search(ctx_a, "Show net revenue by shipping state", provider=broken)
        self.assertEqual(degraded.degraded_mode, "lexical_fallback")
        self.assertTrue(len(degraded.hits) > 0)
        self.assertEqual(len(degraded.golden_sql_hits), 1)
        self.assertEqual(degraded.golden_sql_hits[0].channel, "lexical_fallback")

        # Strict tenant isolation: tenant-beta sees ZERO cards/enums/goldens from tenant-alpha
        res_b = retriever.search(ctx_b, "Show net revenue by shipping state", provider=p1024)
        self.assertEqual(res_b.hits, [])
        self.assertEqual(res_b.enum_matches, [])
        self.assertEqual(res_b.golden_sql_hits, [])

    def test_ambiguity_gate_metrics_graph_roles_same_col_literals_and_defaults(self) -> None:
        ir, graph, mdl = _build_fixture()
        artifact = ComposableMDLCompiler().compile(ir, graph, mdl)
        retriever = FourChannelHybridRetriever()
        ctx = TenantContext(tenant_id="11111111-1111-4111-8111-111111111111")
        p1024 = DeterministicHashEmbeddingProvider(model_id="bge-m3", dimensions=1024)
        retriever.index_compiled_artifact(ctx, artifact, schema_ir=ir, provider=p1024)

        gate = DeterministicAmbiguityGate()

        # 1. Competing metrics + semantic role-playing dimensions ("revenue by state")
        r1 = retriever.search(ctx, "Show revenue by state", provider=p1024)
        d1 = gate.evaluate("Show revenue by state", r1)
        self.assertTrue(d1.needs_clarification)
        prompt_types = {p.ambiguity_type for p in d1.prompts}
        self.assertIn("competing_metrics", prompt_types)
        self.assertIn("unpinned_role_playing_join", prompt_types)

        # 1-click user selections resolve both prompts cleanly
        metric_prompt = next(p for p in d1.prompts if p.ambiguity_type == "competing_metrics")
        role_prompt = next(p for p in d1.prompts if p.ambiguity_type == "unpinned_role_playing_join")
        d1_resolved = gate.evaluate(
            "Show revenue by state",
            r1,
            user_selections={
                metric_prompt.ambiguity_key: "metric:net_revenue",
                role_prompt.ambiguity_key: "dimension:shipping_state",
            },
        )
        self.assertFalse(d1_resolved.needs_clarification)
        self.assertEqual(d1_resolved.resolved_metric_ids, ["metric:net_revenue"])
        self.assertIn("orders_to_shipping_address", d1_resolved.resolved_join_pins)

        # 2. Graph-level unpinned role-playing ambiguity from SteinerJoinPlan + learned default
        unpinned_plan = graph.resolve_join_plan(["public.orders", "public.addresses"])
        r_plain = retriever.search(ctx, "Count orders by address", provider=p1024)
        # Strip semantic dimension hits to prove graph-level Steiner role ambiguity triggers independently
        r_no_dims = r_plain.model_copy(
            update={"hits": [h for h in r_plain.hits if h.card.object_type != "dimension"]}
        )
        d_graph = gate.evaluate("Count orders by address", r_no_dims, join_plan=unpinned_plan)
        self.assertTrue(d_graph.needs_clarification)
        g_prompt = next(
            p for p in d_graph.prompts if p.ambiguity_key == "role_join:public.orders->public.addresses"
        )
        self.assertEqual(g_prompt.ambiguity_type, "unpinned_role_playing_join")

        # Applying learned default_preferences resolves graph-level role join silently!
        d_default = gate.evaluate(
            "Count orders by address",
            r_no_dims,
            join_plan=unpinned_plan,
            default_preferences={
                "role_join:public.orders->public.addresses": "orders_to_shipping_address"
            },
        )
        self.assertFalse(d_default.needs_clarification)
        self.assertIn("orders_to_shipping_address", d_default.resolved_join_pins)
        self.assertIn("role_join:public.orders->public.addresses", d_default.applied_default_keys)

        # 3A. Multi-column entity literal collision ("Apple" in products.brand AND customers.name)
        r_apple = retriever.search(ctx, "Net revenue for Apple", provider=p1024)
        d_apple = gate.evaluate("Net revenue for Apple", r_apple)
        self.assertTrue(d_apple.needs_clarification)
        self.assertTrue(
            any(p.ambiguity_type == "ambiguous_entity_literal" for p in d_apple.prompts)
        )

        # 3B. Same-column multi-value entity literal collision ("Apex" -> Apex Corp / Apex Labs / Apex Logistics)
        r_apex = retriever.search(ctx, "Net revenue for Apex", provider=p1024)
        d_apex = gate.evaluate("Net revenue for Apex", r_apex)
        self.assertTrue(d_apex.needs_clarification)
        apex_prompt = next(p for p in d_apex.prompts if p.ambiguity_type == "ambiguous_entity_literal")
        self.assertGreaterEqual(len(apex_prompt.options), 3)

        # Exact single literal ("Apex Labs") resolves unambiguously without prompting!
        r_apex_exact = retriever.search(ctx, "Net revenue for Apex Labs", provider=p1024)
        d_apex_exact = gate.evaluate("Net revenue for Apex Labs", r_apex_exact)
        self.assertFalse(
            any(p.ambiguity_type == "ambiguous_entity_literal" for p in d_apex_exact.prompts)
        )
        self.assertTrue(
            any(e.matched_value == "Apex Labs" for e in d_apex_exact.resolved_enum_filters)
        )


if __name__ == "__main__":
    unittest.main()
