"""Milestone 1 Deterministic Unit Suite.

Verifies:
  1. Multi-dialect DDL parsing & Canonical Schema IR type normalization
  2. Incremental Schema Drift Diffing + rename suggestion + Layer 2 impact checks
  3. 4-Stage PK/FK Inference:
     - Zero-FK live DB via Query-Log AST Mining + Bloom Filter IND
     - Anti-triviality rejection (orders.quantity 1..10 vs countries.id 1..10)
     - Role-playing dimensions (billing_address_id vs shipping_address_id)
     - Composite 2-column PK/FK (org_id, invoice_no)
     - Polymorphic associations (audit_logs entity_type + entity_id)
     - M:N bridge table classification (order_tags)
  4. Pinned Weighted Steiner Tree Join Resolver:
     - Auto-injecting bridge tables
     - Semantic join pinning (shipping_address vs billing_address)
     - Chasm trap detection (orders + refunds converging on accounts)
     - 500-table graph stress latency test (< 50ms even in pure-Python fallback)
"""

from __future__ import annotations

from pathlib import Path
import time
import unittest

from meridian_bi.engine import (
    BloomFilter,
    CanonicalSchemaIR,
    ColumnIR,
    ColumnStats,
    EnumValueStat,
    IncrementalDriftEngine,
    JoinEdge,
    MultiDialectDDLParser,
    PKFKInferenceEngine,
    QueryLogJoinMiner,
    SemanticBindingRef,
    TableIR,
    TypeFamily,
    WeightedJoinGraph,
    compute_table_fingerprint,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"


class InMemorySampleProvider:
    """Deterministic in-memory live sample & Bloom filter provider for tests."""

    def __init__(self, table_rows: dict[str, list[dict[str, object]]]):
        self.table_rows = table_rows

    def get_column_sample(
        self,
        table_fqn: str,
        columns: tuple[str, ...],
        predicate: tuple[str, str] | None = None,
        limit: int = 1000,
    ) -> list[object]:
        rows = self.table_rows.get(table_fqn, [])
        if predicate is not None:
            pcol, pval = predicate
            rows = [r for r in rows if r.get(pcol) == pval]
        seen: list[object] = []
        seen_set: set[object] = set()
        for r in rows:
            val = r.get(columns[0]) if len(columns) == 1 else tuple(r.get(c) for c in columns)
            if val is None or (isinstance(val, tuple) and any(v is None for v in val)):
                continue
            if val not in seen_set:
                seen_set.add(val)
                seen.append(val)
            if len(seen) >= limit:
                break
        return seen

    def get_pk_bloom_or_set(
        self, table_fqn: str, pk_columns: tuple[str, ...]
    ) -> BloomFilter | None:
        samples = self.get_column_sample(table_fqn, pk_columns, limit=10_000)
        if not samples:
            return None
        bf = BloomFilter(max(len(samples), 64), false_positive_rate=0.005)
        for v in samples:
            bf.add(v)
        return bf


class TestMilestone1DeterministicEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = MultiDialectDDLParser()
        self.pkfk = PKFKInferenceEngine()
        self.miner = QueryLogJoinMiner()

    def _build_live_ecommerce_fixture(self) -> tuple[CanonicalSchemaIR, InMemorySampleProvider, list[tuple[str, str]]]:
        ddl = (FIXTURES_DIR / "messy_ecommerce.sql").read_text(encoding="utf-8")
        ir = self.parser.parse(ddl, tenant_id="tenant-acme", dialect="postgres")
        ir.source_mode = "live_db"

        # Populate realistic catalog row estimates & stats
        row_estimates = {
            "public.regions": 36,
            "public.countries": 10,
            "public.addresses": 200,
            "public.accounts": 100,
            "public.orders": 500,
            "public.refunds": 60,
            "public.tags": 20,
            "public.order_tags": 300,
            "public.audit_logs": 400,
        }
        for tbl in ir.tables:
            tbl.est_rows = row_estimates[tbl.fqn]
            if tbl.short_name in ("orders", "refunds"):
                tbl.role_hint = "fact"
            elif tbl.short_name in ("regions", "countries", "addresses", "accounts", "tags"):
                tbl.role_hint = "dimension"

        # Set key column stats (unique PKs + enum values + anti-triviality quantity 1..10)
        def set_stats(t_short: str, col_name: str, stats: ColumnStats) -> None:
            t = ir.get_table(t_short)
            assert t is not None
            c = t.get_column(col_name)
            assert c is not None
            c.stats = stats

        set_stats("regions", "id", ColumnStats(null_ratio=0.0, approx_ndv=36, min_val=1, max_val=36))
        set_stats("countries", "id", ColumnStats(null_ratio=0.0, approx_ndv=10, min_val=1, max_val=10))
        set_stats("addresses", "id", ColumnStats(null_ratio=0.0, approx_ndv=200, min_val=1, max_val=200))
        set_stats("addresses", "region_id", ColumnStats(null_ratio=0.0, approx_ndv=30, min_val=1, max_val=36))
        set_stats("accounts", "id", ColumnStats(null_ratio=0.0, approx_ndv=100, min_val=1, max_val=100))
        set_stats("accounts", "region_id", ColumnStats(null_ratio=0.0, approx_ndv=25, min_val=1, max_val=36))
        set_stats("orders", "order_id", ColumnStats(null_ratio=0.0, approx_ndv=500, min_val=1, max_val=500))
        set_stats("orders", "account_id", ColumnStats(null_ratio=0.0, approx_ndv=95, min_val=1, max_val=100))
        set_stats("orders", "billing_address_id", ColumnStats(null_ratio=0.0, approx_ndv=150, min_val=1, max_val=200))
        set_stats("orders", "shipping_address_id", ColumnStats(null_ratio=0.0, approx_ndv=160, min_val=1, max_val=200))
        set_stats("orders", "quantity", ColumnStats(null_ratio=0.0, approx_ndv=10, min_val=1, max_val=10))
        set_stats("refunds", "refund_id", ColumnStats(null_ratio=0.0, approx_ndv=60, min_val=1, max_val=60))
        set_stats("refunds", "account_id", ColumnStats(null_ratio=0.0, approx_ndv=40, min_val=1, max_val=100))
        set_stats("refunds", "original_order_id", ColumnStats(null_ratio=0.0, approx_ndv=55, min_val=1, max_val=500))
        set_stats("tags", "id", ColumnStats(null_ratio=0.0, approx_ndv=20, min_val=1, max_val=20))
        set_stats("order_tags", "order_id", ColumnStats(null_ratio=0.0, approx_ndv=200, min_val=1, max_val=500))
        set_stats("order_tags", "tag_id", ColumnStats(null_ratio=0.0, approx_ndv=20, min_val=1, max_val=20))
        set_stats("audit_logs", "log_id", ColumnStats(null_ratio=0.0, approx_ndv=400, min_val=1, max_val=400))
        set_stats(
            "audit_logs",
            "entity_type",
            ColumnStats(
                null_ratio=0.0,
                approx_ndv=2,
                enum_values=[EnumValueStat("Order", 0.7), EnumValueStat("Account", 0.3)],
            ),
        )

        # Build synthetic live table rows for Bloom Filter IND testing
        table_rows: dict[str, list[dict[str, object]]] = {
            "public.regions": [{"id": i} for i in range(1, 37)],
            "public.countries": [{"id": i} for i in range(1, 11)],
            "public.addresses": [{"id": i, "region_id": (i % 36) + 1} for i in range(1, 201)],
            "public.accounts": [{"id": i, "region_id": (i % 36) + 1} for i in range(1, 101)],
            "public.orders": [
                {
                    "order_id": i,
                    "account_id": (i % 100) + 1,
                    "billing_address_id": (i % 200) + 1,
                    "shipping_address_id": ((i + 7) % 200) + 1,
                    "quantity": (i % 10) + 1,
                }
                for i in range(1, 501)
            ],
            "public.refunds": [
                {
                    "refund_id": i,
                    "account_id": (i % 100) + 1,
                    "original_order_id": (i * 5) % 500 + 1,
                }
                for i in range(1, 61)
            ],
            "public.tags": [{"id": i} for i in range(1, 21)],
            "public.order_tags": [
                {"order_id": (i % 250) + 1, "tag_id": (i % 20) + 1}
                for i in range(1, 301)
            ],
            "public.audit_logs": [
                {"log_id": i, "entity_type": "Order", "entity_id": (i % 500) + 1}
                for i in range(1, 201)
            ]
            + [
                {"log_id": 200 + i, "entity_type": "Account", "entity_id": (i % 100) + 1}
                for i in range(1, 101)
            ],
        }

        query_logs = [
            (
                "SELECT SUM(o.amount - o.discount) FROM public.orders o "
                "JOIN public.accounts a ON o.account_id = a.id WHERE o.status = 'completed';",
                f"analyst_{i}",
            )
            for i in range(15)
        ] + [
            (
                "SELECT SUM(r.refund_amount) FROM public.refunds r "
                "JOIN public.accounts a ON r.account_id = a.id;",
                f"finance_{i}",
            )
            for i in range(10)
        ]
        return ir, InMemorySampleProvider(table_rows), query_logs

    def test_01_live_zero_fk_inference_role_playing_polymorphic_and_bridge(self) -> None:
        ir, sampler, logs = self._build_live_ecommerce_fixture()
        mined_joins, mined_metrics = self.miner.mine(logs, ir)

        self.assertGreaterEqual(len(mined_joins), 2)
        self.assertTrue(any("SUM(o.amount - o.discount)" in m.expression for m in mined_metrics))

        result = self.pkfk.infer(ir, mined_joins=mined_joins, sample_provider=sampler)

        # Stage 1: Single & composite PK detection
        self.assertEqual(result.inferred_pks["public.orders"], ["order_id"])
        self.assertEqual(result.inferred_pks["public.accounts"], ["id"])
        self.assertEqual(set(result.inferred_pks["public.order_tags"]), {"order_id", "tag_id"})

        # M:N Bridge Table detection
        self.assertIn("public.order_tags", result.bridge_tables)

        active_map = {(e.src_table, e.join_pairs[0][0], e.dst_table): e for e in result.active_edges}

        # Implicit joins recovered with high confidence
        self.assertIn(("public.orders", "account_id", "public.accounts"), active_map)
        self.assertGreaterEqual(active_map[("public.orders", "account_id", "public.accounts")].confidence, 0.94)
        self.assertIn(("public.accounts", "region_id", "public.regions"), active_map)
        self.assertIn(("public.addresses", "region_id", "public.regions"), active_map)

        # Role-playing dimensions produce TWO distinct labeled edges
        billing_edge = active_map.get(("public.orders", "billing_address_id", "public.addresses"))
        shipping_edge = active_map.get(("public.orders", "shipping_address_id", "public.addresses"))
        self.assertIsNotNone(billing_edge)
        self.assertIsNotNone(shipping_edge)
        assert billing_edge is not None and shipping_edge is not None
        self.assertEqual(billing_edge.role_alias, "billing_address")
        self.assertEqual(shipping_edge.role_alias, "shipping_address")

        # Polymorphic audit_logs edges carry mandatory predicate_clause
        poly_edges = [e for e in result.edges if e.is_polymorphic and e.src_table == "public.audit_logs"]
        self.assertEqual(len(poly_edges), 2)
        predicates = {e.predicate_clause for e in poly_edges}
        self.assertIn("public.audit_logs.entity_type = 'Order'", predicates)
        self.assertIn("public.audit_logs.entity_type = 'Account'", predicates)

        # Anti-triviality guard: orders.quantity (1..10) MUST NOT link to countries.id (1..10)
        self.assertFalse(
            any(
                e.src_table == "public.orders"
                and e.join_pairs == [("quantity", "id")]
                and e.dst_table == "public.countries"
                for e in result.edges
            )
        )

    def test_02_snowflake_raw_ddl_composite_keys_and_polymorphic_check(self) -> None:
        ddl = (FIXTURES_DIR / "saas_composite_ddl.sql").read_text(encoding="utf-8")
        ir = self.parser.parse(ddl, tenant_id="tenant-saas", dialect="snowflake")
        self.assertEqual(ir.source_mode, "ddl_only")

        result = self.pkfk.infer(ir)

        # Composite PK detected from UNIQUE (org_id, invoice_no)
        self.assertEqual(result.inferred_pks["analytics.invoices"], ["org_id", "invoice_no"])

        # Composite FK edge detected on invoice_lines -> invoices
        comp_edges = [e for e in result.active_edges if e.is_composite]
        self.assertEqual(len(comp_edges), 1)
        self.assertEqual(comp_edges[0].src_table, "analytics.invoice_lines")
        self.assertEqual(comp_edges[0].dst_table, "analytics.invoices")
        self.assertEqual(
            comp_edges[0].join_pairs,
            [("org_id", "org_id"), ("invoice_no", "invoice_no")],
        )

        # Explicit inline REFERENCES extracted at confidence 1.0
        exp_edge = next(e for e in result.active_edges if e.source == "explicit")
        self.assertEqual(exp_edge.confidence, 1.0)
        self.assertEqual(exp_edge.dst_table, "analytics.workspaces")

        # Polymorphic CHECK constraint edge detected in DDL-only mode
        poly = [e for e in result.edges if e.is_polymorphic]
        self.assertEqual(len(poly), 1)
        self.assertEqual(poly[0].predicate_clause, "analytics.audit_events.entity_type = 'Workspace'")

    def test_03_pinned_steiner_tree_bridge_injection_and_chasm_detection(self) -> None:
        ir, sampler, logs = self._build_live_ecommerce_fixture()
        mined_joins, _ = self.miner.mine(logs, ir)
        result = self.pkfk.infer(ir, mined_joins=mined_joins, sample_provider=sampler)
        graph = WeightedJoinGraph.from_schema_and_edges(ir, result.active_edges)

        # Verify tenant-scoped Redis cache key prefix
        self.assertEqual(graph.cache_key(), "t:tenant-acme:graph:v1")

        # Case A: Auto-inject intermediate bridge (orders -> accounts -> regions)
        plan_default = graph.resolve_join_plan(["public.orders", "public.regions"])
        self.assertIn("public.accounts", plan_default.injected_bridges)
        self.assertEqual(len(plan_default.edges), 2)
        self.assertEqual(len(plan_default.disconnected_tables), 0)

        # Case B: Semantic Join Pin forces shipping_address instead of billing_address or accounts
        plan_shipping = graph.resolve_join_plan(
            target_tables=["public.orders", "public.regions"],
            join_pins=["orders_to_shipping_address", "addresses_to_regions"],
        )
        edge_names = {e.edge_name for e in plan_shipping.edges}
        self.assertIn("orders_to_shipping_address", edge_names)
        self.assertNotIn("orders_to_billing_address", edge_names)
        self.assertIn("public.addresses", plan_shipping.injected_bridges)

        # Case C: Multi-fact Chasm Trap detection when querying orders + refunds via accounts
        plan_chasm = graph.resolve_join_plan(
            target_tables=["public.orders", "public.refunds", "public.accounts"],
            aggregated_tables=["public.orders", "public.refunds"],
        )
        chasm_warnings = [w for w in plan_chasm.fanout_warnings if w.kind == "chasm_trap"]
        self.assertGreaterEqual(len(chasm_warnings), 1)
        self.assertEqual(chasm_warnings[0].shared_dimension, "public.accounts")

        # Serialization round-trip preserves exact graph structure
        restored = WeightedJoinGraph.from_dict(graph.to_dict())
        self.assertEqual(len(restored.edges), len(graph.edges))

    def test_04_incremental_schema_drift_diff_and_layer2_impact(self) -> None:
        ddl_v1 = (FIXTURES_DIR / "messy_ecommerce.sql").read_text(encoding="utf-8")
        ir_v1 = self.parser.parse(ddl_v1, tenant_id="tenant-acme", dialect="postgres")

        # Simulate upstream rename: orders.discount -> orders.discount_amount & drop addresses.postal_code
        ddl_v2 = ddl_v1.replace("discount NUMERIC(12, 2)", "discount_amount NUMERIC(12, 2)").replace(
            "postal_code VARCHAR(20),\n", ""
        )
        ir_v2 = self.parser.parse(ddl_v2, tenant_id="tenant-acme", dialect="postgres")

        # Ensure unchanged table fingerprints stay identical
        self.assertEqual(
            compute_table_fingerprint(ir_v1.get_table("regions")),  # type: ignore[arg-type]
            compute_table_fingerprint(ir_v2.get_table("regions")),  # type: ignore[arg-type]
        )

        bindings = [
            SemanticBindingRef(
                object_kind="metric",
                object_key="net_revenue",
                column_refs=["public.orders.amount", "public.orders.discount"],
            ),
            SemanticBindingRef(
                object_kind="dimension",
                object_key="shipping_state",
                column_refs=["public.regions.state_code"],
                join_pins=["orders_to_shipping_address"],
            ),
        ]

        drift = IncrementalDriftEngine().diff(
            old_ir=ir_v1,
            new_ir=ir_v2,
            semantic_bindings=bindings,
            active_edge_names={"orders_to_shipping_address"},
        )

        self.assertEqual(set(drift.modified_tables), {"public.orders", "public.addresses"})
        self.assertIn("public.regions", drift.unchanged_tables)
        self.assertNotIn("public.regions", drift.tables_requiring_reprofile)
        self.assertEqual(drift.suggested_column_renames["public.orders"], {"discount": "discount_amount"})

        # Layer 2 net_revenue MUST be flagged needs_review_drift with actionable rename suggestion
        self.assertEqual(len(drift.impacted_semantics), 1)
        impacted = drift.impacted_semantics[0]
        self.assertEqual(impacted.object_key, "net_revenue")
        self.assertEqual(impacted.drift_status, "needs_review_drift")
        self.assertEqual(
            impacted.suggested_renames["public.orders.discount"],
            "public.orders.discount_amount",
        )

    def test_05_500_table_stress_steiner_tree_latency(self) -> None:
        tables: dict[str, dict[str, object]] = {}
        edges: list[JoinEdge] = []
        for i in range(500):
            fqn = f"dw.tbl_{i}"
            tables[fqn] = {"fqn": fqn, "short_name": f"tbl_{i}", "role_hint": "dimension"}
            if i > 0:
                parent = f"dw.tbl_{(i - 1) // 3}"
                edges.append(
                    JoinEdge(
                        edge_id=f"e_{i}",
                        edge_name=f"tbl_{i}_to_parent",
                        src_table=fqn,
                        dst_table=parent,
                        join_pairs=[("parent_id", "id")],
                        cardinality="N:1",
                        source="inferred",
                        confidence=0.95,
                        status="active",
                        edge_weight=0.5,
                    )
                )

        graph = WeightedJoinGraph(tenant_id="stress-500", tables=tables, edges=edges)
        t0 = time.perf_counter()
        plan = graph.resolve_join_plan(["dw.tbl_499", "dw.tbl_320", "dw.tbl_125", "dw.tbl_42"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(len(plan.disconnected_tables), 0)
        self.assertGreater(len(plan.edges), 4)
        self.assertLess(elapsed_ms, 50.0, f"500-table Steiner Tree took {elapsed_ms:.2f}ms (expected < 50ms)")

    def test_06_live_profiler_tablesample_and_pii_detection(self) -> None:
        from meridian_bi.engine import (
            DBAdapterSampleProvider,
            DialectSampleSQLBuilder,
            compute_column_stats_from_rows,
        )

        # Verify bounded TABLESAMPLE SQL across Postgres, Snowflake, and BigQuery (zero COUNT(*))
        pg_sql = DialectSampleSQLBuilder.build_sample_query("postgres", "public.orders", ["order_id", "status"], est_rows=1_000_000, max_rows=50_000)
        self.assertIn("TABLESAMPLE SYSTEM (5.0)", pg_sql)
        self.assertNotIn("COUNT(*)", pg_sql)

        bq_sql = DialectSampleSQLBuilder.build_sample_query("bigquery", "analytics.orders", ["order_id"], est_rows=2_000_000, max_rows=50_000)
        self.assertIn("TABLESAMPLE SYSTEM (2.5 PERCENT)", bq_sql)

        # Verify enum capture + PII email detection from sampled rows
        email_col = ColumnIR(name="contact_info", raw_type="varchar(255)", type_family=TypeFamily.STRING)
        status_col = ColumnIR(name="status", raw_type="varchar(32)", type_family=TypeFamily.STRING)
        sample_rows = [
            {"contact_info": "alice@acme.com", "status": "completed"},
            {"contact_info": "bob@acme.com", "status": "completed"},
            {"contact_info": "carol@acme.com", "status": "pending"},
            {"contact_info": None, "status": "refunded"},
        ]
        email_stats = compute_column_stats_from_rows(email_col, sample_rows)
        status_stats = compute_column_stats_from_rows(status_col, sample_rows)

        self.assertEqual(email_stats.pii_candidate, "email")
        self.assertEqual(email_stats.null_ratio, 0.25)
        self.assertEqual({e.val for e in status_stats.enum_values}, {"completed", "pending", "refunded"})

        # Verify DBAdapterSampleProvider parameterized polymorphic query builder
        captured: list[tuple[str, list[object]]] = []

        def fake_exec(sql: str, params: list[object]) -> list[tuple[object, ...]]:
            captured.append((sql, params))
            return [(101,), (102,), (103,)]

        provider = DBAdapterSampleProvider("postgres", fake_exec)
        vals = provider.get_column_sample("public.audit_logs", ("entity_id",), predicate=("entity_type", "Order"), limit=500)
        self.assertEqual(vals, [101, 102, 103])
        self.assertIn('"entity_type" = %s', captured[0][0])
        self.assertEqual(captured[0][1], ["Order"])


if __name__ == "__main__":
    unittest.main()
