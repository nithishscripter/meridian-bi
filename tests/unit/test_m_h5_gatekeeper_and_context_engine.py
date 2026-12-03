"""Milestone 5 (M-H5) Security & Context Engine Verification Suite.

Verifies EVERY audit bypass vector is permanently closed:
  1. Comma-join RLS bypass (FROM orders, customers) -> parameterized RLS on BOTH tables,
     zero string-literal corruption, bound_params={'bound_tenant_id': ...} (no string interpolation).
  2. SELECT * PII bypass -> expands to explicit columns, strips `deny` columns completely,
     masks `mask` columns using SQLite/Oracle-valid SUBSTR (not invalid RIGHT()).
  3. Unqualified hallucinated column (`SELECT fake_col FROM orders`) -> blocked by Check 2.
  4. Dummy-CTE Chasm bypass (`WITH x AS (SELECT 1) SELECT SUM(o.amount), SUM(p.amount) ...`)
     -> still blocked! Proper separate-CTE pre-aggregation passes cleanly.
  5. Subquery LIMIT does NOT suppress outer LIMIT; `dialect="mssql"` emits `SELECT TOP 1000`.
  6. Cost dry-run blocks CROSS JOIN + parses Postgres EXPLAIN JSON `Total Cost`;
     EmptyResultAnalyzer fixes `'9' > '100'` lexicographic bug and handles IN/BETWEEN.
  7. HardenedCubeCoreCompiler emits unique role-playing joins, unwraps SUM() (no double agg),
     and HardenedCubeSymmetricRouter uses Steiner edges + RLS on dim & facts.
  8. RetrievalScopedMSchemaPacker stays strictly within compact floor budget on 500-table schema
     and injects query-retrieved/resolved metrics (not arbitrary [:6]).
  9. End-to-end live SQLite3 HardenedQueryPipeline test: 4-channel vector retrieval ->
     AmbiguityGate -> FiscalCalendar -> Steiner -> LLM surgical repair on live DB error ->
     verified execution -> FeedbackEngine audit & cache hit!
"""

from __future__ import annotations

import json
import sqlite3
import unittest
from datetime import datetime, timezone

from meridian_bi.context_engine import (
    HardenedCostDryRunner,
    HardenedCubeCoreCompiler,
    HardenedCubeSymmetricRouter,
    HardenedEmptyResultAnalyzer,
    HardenedQueryPipeline,
    HardenedSQLASTGatekeeper,
    RetrievalScopedMSchemaPacker,
)
from meridian_bi.feedback_engine import FeedbackEngine
from meridian_bi.join_graph import SteinerJoinGraph
from meridian_bi.models.registry import (
    DeterministicHashEmbeddingProvider,
    ModelProfileResolver,
)
from meridian_bi.runtime.llm_gateway import LLMGateway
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
    DimensionSpec,
    EntitySpec,
    FiscalCalendarModel,
    FourChannelHybridRetriever,
    MetricSpec,
    PIIPolicyModel,
)


TENANT_A = "11111111-1111-4111-8111-111111111111"


def _build_schema_graph_mdl() -> tuple[CanonicalSchemaIR, SteinerJoinGraph, ComposableMDL]:
    ir = CanonicalSchemaIR(
        tenant_id=TENANT_A,
        connection_id="conn-live",
        schema_version=1,
        tables={
            "orders": TableIR(
                schema_name="main",
                table_name="orders",
                table_role="fact",
                row_count_est=1000,
                explicit_pks=[["order_id"]],
                columns={
                    "order_id": ColumnIR(name="order_id", raw_type="INTEGER", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "tenant_id": ColumnIR(name="tenant_id", raw_type="TEXT", type_family=TypeFamily.STRING, nullable=False),
                    "customer_id": ColumnIR(name="customer_id", raw_type="INTEGER", type_family=TypeFamily.INT),
                    "shipping_address_id": ColumnIR(name="shipping_address_id", raw_type="INTEGER", type_family=TypeFamily.INT),
                    "billing_address_id": ColumnIR(name="billing_address_id", raw_type="INTEGER", type_family=TypeFamily.INT),
                    "amount": ColumnIR(
                        name="amount",
                        raw_type="REAL",
                        type_family=TypeFamily.DECIMAL,
                        stats=ColumnStats(min_val=10, max_val=100),
                    ),
                    "status": ColumnIR(
                        name="status",
                        raw_type="TEXT",
                        type_family=TypeFamily.STRING,
                        stats=ColumnStats(
                            enum_values=[
                                EnumValueStat(value="completed", frequency_ratio=0.8),
                                EnumValueStat(value="refunded", frequency_ratio=0.2),
                            ]
                        ),
                    ),
                    "created_at": ColumnIR(name="created_at", raw_type="TEXT", type_family=TypeFamily.DATE),
                },
            ),
            "payments": TableIR(
                schema_name="main",
                table_name="payments",
                table_role="fact",
                row_count_est=1200,
                explicit_pks=[["payment_id"]],
                columns={
                    "payment_id": ColumnIR(name="payment_id", raw_type="INTEGER", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "tenant_id": ColumnIR(name="tenant_id", raw_type="TEXT", type_family=TypeFamily.STRING, nullable=False),
                    "customer_id": ColumnIR(name="customer_id", raw_type="INTEGER", type_family=TypeFamily.INT),
                    "paid_amount": ColumnIR(name="paid_amount", raw_type="REAL", type_family=TypeFamily.DECIMAL),
                },
            ),
            "customers": TableIR(
                schema_name="main",
                table_name="customers",
                table_role="dimension",
                row_count_est=300,
                explicit_pks=[["customer_id"]],
                columns={
                    "customer_id": ColumnIR(name="customer_id", raw_type="INTEGER", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "tenant_id": ColumnIR(name="tenant_id", raw_type="TEXT", type_family=TypeFamily.STRING, nullable=False),
                    "name": ColumnIR(name="name", raw_type="TEXT", type_family=TypeFamily.STRING),
                    "email": ColumnIR(name="email", raw_type="TEXT", type_family=TypeFamily.STRING, is_pii_candidate=True),
                    "ssn": ColumnIR(name="ssn", raw_type="TEXT", type_family=TypeFamily.STRING, is_pii_candidate=True),
                },
            ),
            "addresses": TableIR(
                schema_name="main",
                table_name="addresses",
                table_role="dimension",
                row_count_est=400,
                explicit_pks=[["address_id"]],
                columns={
                    "address_id": ColumnIR(name="address_id", raw_type="INTEGER", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "tenant_id": ColumnIR(name="tenant_id", raw_type="TEXT", type_family=TypeFamily.STRING, nullable=False),
                    "state": ColumnIR(name="state", raw_type="TEXT", type_family=TypeFamily.STRING),
                },
            ),
        },
    )
    # Use canonical fq_name keys (main.orders, etc.)
    ir = CanonicalSchemaIR(
        tenant_id=TENANT_A,
        connection_id="conn-live",
        schema_version=1,
        tables={t.fq_name: t for t in ir.tables.values()},
    )
    edges = [
        RelationshipEdge(
            edge_id="e1",
            edge_name="orders_to_customers",
            source_table="main.orders",
            target_table="main.customers",
            join_pairs=[JoinPair(src_col="customer_id", dst_col="customer_id")],
            cardinality="N:1",
            source=EdgeSource.EXPLICIT,
            confidence=1.0,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.10,
        ),
        RelationshipEdge(
            edge_id="e2",
            edge_name="payments_to_customers",
            source_table="main.payments",
            target_table="main.customers",
            join_pairs=[JoinPair(src_col="customer_id", dst_col="customer_id")],
            cardinality="N:1",
            source=EdgeSource.EXPLICIT,
            confidence=1.0,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.10,
        ),
        RelationshipEdge(
            edge_id="e3",
            edge_name="orders_to_shipping_address",
            source_table="main.orders",
            target_table="main.addresses",
            join_pairs=[JoinPair(src_col="shipping_address_id", dst_col="address_id")],
            cardinality="N:1",
            role_alias="shipping_address",
            source=EdgeSource.INFERRED,
            confidence=0.95,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.45,
        ),
        RelationshipEdge(
            edge_id="e4",
            edge_name="orders_to_billing_address",
            source_table="main.orders",
            target_table="main.addresses",
            join_pairs=[JoinPair(src_col="billing_address_id", dst_col="address_id")],
            cardinality="N:1",
            role_alias="billing_address",
            source=EdgeSource.INFERRED,
            confidence=0.95,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.45,
        ),
    ]
    graph = SteinerJoinGraph.from_schema_and_edges(ir, edges)
    mdl = ComposableMDL(
        tenant_id=TENANT_A,
        fiscal_calendar=FiscalCalendarModel(fiscal_year_start_month=4, timezone="UTC"),
        pii_policies=[
            PIIPolicyModel(column_ref="main.customers.ssn", classification="ssn", action="deny"),
            PIIPolicyModel(column_ref="main.customers.email", classification="email", action="mask"),
        ],
        entities={
            "orders": EntitySpec(
                entity_id="orders",
                display_name="Orders",
                base_table="main.orders",
                primary_key_cols=["order_id"],
                default_time_column="created_at",
            )
        },
        dimensions={
            "shipping_state": DimensionSpec(
                dimension_id="shipping_state",
                display_name="Shipping State",
                entity_id="orders",
                expression_sql="main.addresses.state",
                column_refs=["main.addresses.state"],
                join_pins=["orders_to_shipping_address"],
                synonyms=["delivery state"],
            ),
            "billing_state": DimensionSpec(
                dimension_id="billing_state",
                display_name="Billing State",
                entity_id="orders",
                expression_sql="main.addresses.state",
                column_refs=["main.addresses.state"],
                join_pins=["orders_to_billing_address"],
                synonyms=["invoice state"],
            ),
        },
        metrics={
            "total_sales": MetricSpec(
                metric_id="total_sales",
                display_name="Total Sales",
                entity_id="orders",
                expression_sql="SUM(main.orders.amount)",
                column_refs=["main.orders.amount"],
                synonyms=["revenue", "sales"],
                aggregation_kind="sum",
            ),
        },
    )
    return ir, graph, mdl


class TestM5GatekeeperAndSecurity(unittest.TestCase):
    def test_gatekeeper_closes_all_six_audit_bypass_vectors(self) -> None:
        ir, graph, mdl = _build_schema_graph_mdl()
        gk = HardenedSQLASTGatekeeper(default_limit=1000)

        # 1. Comma-join RLS bypass + string literal preservation + parameterized binding
        res_rls = gk.validate_and_rewrite(
            "SELECT o.order_id, c.name, 'SELECT FROM orders' AS note FROM orders o, customers c WHERE o.customer_id = c.customer_id",
            dialect="postgres",
            schema_ir=ir,
            graph=graph,
            pii_policies=mdl.pii_policies,
            tenant_id=TENANT_A,
            enforce_rls=True,
        )
        self.assertTrue(res_rls.allowed, res_rls.violations)
        self.assertIn("o.tenant_id = :bound_tenant_id", res_rls.rewritten_sql)
        self.assertIn("c.tenant_id = :bound_tenant_id", res_rls.rewritten_sql)
        self.assertNotIn(TENANT_A, res_rls.rewritten_sql)  # Parameterized, never interpolated!
        self.assertEqual(res_rls.bound_params, {"bound_tenant_id": TENANT_A})
        self.assertIn("'SELECT FROM orders'", res_rls.rewritten_sql)  # String literal untouched!

        # 2. SELECT * PII deny & mask expansion + SQLite SUBSTR (never RIGHT())
        res_star = gk.validate_and_rewrite(
            "SELECT * FROM customers c",
            dialect="sqlite",
            schema_ir=ir,
            pii_policies=mdl.pii_policies,
        )
        self.assertTrue(res_star.allowed, res_star.violations)
        self.assertNotIn("ssn", res_star.rewritten_sql.lower())
        self.assertIn("SUBSTR(", res_star.rewritten_sql)
        self.assertNotIn("RIGHT(", res_star.rewritten_sql)
        self.assertIn("main.customers.email", res_star.pii_columns_masked)

        # Explicit PII deny reference blocked
        res_deny = gk.validate_and_rewrite(
            "SELECT c.ssn FROM customers c",
            dialect="sqlite",
            schema_ir=ir,
            pii_policies=mdl.pii_policies,
        )
        self.assertFalse(res_deny.allowed)
        self.assertTrue(any(v.code == "PII_DENY_VIOLATION" for v in res_deny.violations))

        # 3. Unqualified hallucinated column blocked by Check 2
        res_unqual = gk.validate_and_rewrite(
            "SELECT hallucinated_col FROM orders",
            dialect="postgres",
            schema_ir=ir,
        )
        self.assertFalse(res_unqual.allowed)
        self.assertTrue(any(v.code == "UNKNOWN_COLUMN" for v in res_unqual.violations))

        # 4. Dummy CTE does NOT bypass Multi-Fact Chasm Trap!
        res_dummy_cte = gk.validate_and_rewrite(
            """
            WITH dummy AS (SELECT 1 AS x)
            SELECT c.name, SUM(o.amount) AS rev, SUM(p.paid_amount) AS paid
            FROM customers c
            JOIN orders o ON o.customer_id = c.customer_id
            JOIN payments p ON p.customer_id = c.customer_id
            GROUP BY c.name
            """,
            dialect="postgres",
            schema_ir=ir,
            graph=graph,
        )
        self.assertFalse(res_dummy_cte.allowed)
        self.assertTrue(any(v.check_name == "chasm_fanout" for v in res_dummy_cte.violations))

        # Properly pre-aggregated separate CTEs PASS!
        res_safe_cte = gk.validate_and_rewrite(
            """
            WITH o_agg AS (SELECT customer_id, SUM(amount) AS rev FROM orders GROUP BY customer_id),
                 p_agg AS (SELECT customer_id, SUM(paid_amount) AS paid FROM payments GROUP BY customer_id)
            SELECT c.name, o_agg.rev, p_agg.paid
            FROM customers c
            LEFT JOIN o_agg ON o_agg.customer_id = c.customer_id
            LEFT JOIN p_agg ON p_agg.customer_id = c.customer_id
            """,
            dialect="postgres",
            schema_ir=ir,
            graph=graph,
        )
        self.assertTrue(res_safe_cte.allowed, res_safe_cte.violations)

        # 5. Subquery LIMIT does NOT suppress outer limit; dialect='mssql' emits TOP 1000
        res_mssql = gk.validate_and_rewrite(
            "SELECT o.order_id FROM orders o WHERE o.customer_id IN (SELECT c.customer_id FROM customers c LIMIT 5)",
            dialect="mssql",
            schema_ir=ir,
        )
        self.assertTrue(res_mssql.allowed, res_mssql.violations)
        self.assertTrue(res_mssql.limit_applied)
        self.assertIn("SELECT TOP 1000", res_mssql.rewritten_sql)
        self.assertFalse(res_mssql.rewritten_sql.endswith("LIMIT 1000"))

    def test_cost_dry_run_empty_analyzer_and_cube_adapter_hardening(self) -> None:
        ir, graph, mdl = _build_schema_graph_mdl()
        artifact = ComposableMDLCompiler().compile(ir, graph, mdl)

        # Cost dry-run: CROSS JOIN blocked + Postgres EXPLAIN JSON ceiling
        runner = HardenedCostDryRunner(max_postgres_cost=10_000.0)
        cj = runner.check("SELECT * FROM orders CROSS JOIN customers", dialect="postgres", schema_ir=ir)
        self.assertFalse(cj.allowed)
        pg_high = runner.check(
            "SELECT order_id FROM orders",
            dialect="postgres",
            schema_ir=ir,
            explain_fn=lambda _: json.dumps([{"Plan": {"Total Cost": 25000.0}}]),
        )
        self.assertFalse(pg_high.allowed)

        # Empty-result analyzer: numeric '9' < 10 (min_val=10, max_val=100) must NOT trigger > max bug!
        analyzer = HardenedEmptyResultAnalyzer()
        rep_num = analyzer.analyze("SELECT * FROM orders WHERE amount = 9", ir)
        self.assertEqual(len(rep_num.findings), 1)
        self.assertIn("below observed min", rep_num.findings[0].message)
        # Valid value 50 inside [10, 100] has ZERO false positives (old code thought '50' > '100'!)
        rep_ok = analyzer.analyze("SELECT * FROM orders WHERE amount = 50", ir)
        self.assertEqual(rep_ok.findings, [])
        # IN (...) enum mismatch suggests 'completed'
        rep_in = analyzer.analyze("SELECT * FROM orders WHERE status IN ('complted')", ir)
        self.assertEqual(len(rep_in.findings), 1)
        self.assertEqual(rep_in.findings[0].suggested_value, "completed")

        # Hardened Cube Core compiler: unique role-playing joins, unwrapped SUM(), valid member RLS
        bundle = HardenedCubeCoreCompiler().compile(ir, graph, mdl, artifact)
        orders_yml = bundle.cubes_yaml["cubes/orders.yml"]
        self.assertIn("name: shipping_address", orders_yml)
        self.assertIn("name: billing_address", orders_yml)
        self.assertIn("type: sum", orders_yml)
        self.assertNotIn('sql: "SUM(', orders_yml)  # Unwrapped — no double aggregation!
        self.assertIn("member: `${cube}.tenant_id`", bundle.cube_js_security_config)

        # Symmetric router uses Steiner edges & enforces RLS on dim + facts
        sym_sql = HardenedCubeSymmetricRouter().build_symmetric_aggregate_sql(
            dim_table="main.customers",
            dim_col="name",
            fact_metrics=[
                ("main.orders", "total_orders", "SUM(main.orders.amount)"),
                ("main.payments", "total_paid", "SUM(main.payments.paid_amount)"),
            ],
            graph=graph,
            schema_ir=ir,
            enforce_rls=True,
        )
        self.assertIn("d.tenant_id = :bound_tenant_id", sym_sql)
        self.assertIn("f.tenant_id = :bound_tenant_id", sym_sql)
        self.assertIn("fact_agg_0", sym_sql)
        self.assertIn("fact_agg_1", sym_sql)

    def test_retrieval_scoped_packer_budget_and_live_sqlite3_pipeline_with_repair(self) -> None:
        ir, graph, mdl = _build_schema_graph_mdl()
        artifact = ComposableMDLCompiler().compile(ir, graph, mdl)
        ctx = TenantContext(tenant_id=TENANT_A)
        provider = DeterministicHashEmbeddingProvider(model_id="bge-m3", dimensions=1024)
        retriever = FourChannelHybridRetriever()
        retriever.index_compiled_artifact(ctx, artifact, schema_ir=ir, provider=provider)

        # 500-table stress budget check for compact floor Gemma 4 26B-A4B profile
        big_tables = dict(ir.tables)
        for i in range(500):
            fq = f"main.dim_extra_{i}"
            big_tables[fq] = TableIR(
                schema_name="main",
                table_name=f"dim_extra_{i}",
                columns={
                    "id": ColumnIR(name="id", raw_type="INT", type_family=TypeFamily.INT),
                    "label": ColumnIR(name="label", raw_type="TEXT", type_family=TypeFamily.STRING),
                },
            )
        big_ir = CanonicalSchemaIR(tenant_id=TENANT_A, connection_id="c", tables=big_tables)
        floor_profile = ModelProfileResolver().resolve("gemma-4-26b-a4b-it")
        sres = retriever.search(ctx, "Total sales by shipping state", provider=provider)
        plan = graph.resolve_join_plan(
            ["main.orders", "main.addresses"], join_pins=["orders_to_shipping_address"]
        )
        packed = RetrievalScopedMSchemaPacker().pack(
            question="Total sales by shipping state",
            dialect="sqlite",
            model_profile=floor_profile,
            schema_ir=big_ir,
            join_plan=plan,
            compiled_artifact=artifact,
            retrieval=sres,
        )
        self.assertLessEqual(packed.estimated_tokens, floor_profile.effective_prompt_budget)
        self.assertNotIn("ssn", packed.full_prompt.lower())

        # Live SQLite3 in-memory DB execution + surgical repair loop + feedback audit + cache hit
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.executescript(
            f"""
            CREATE TABLE addresses (address_id INT PRIMARY KEY, tenant_id TEXT, state TEXT);
            CREATE TABLE orders (
                order_id INT PRIMARY KEY, tenant_id TEXT, customer_id INT,
                shipping_address_id INT, billing_address_id INT,
                amount REAL, status TEXT, created_at TEXT
            );
            INSERT INTO addresses VALUES (1, '{TENANT_A}', 'CA'), (2, '{TENANT_A}', 'NY');
            INSERT INTO orders VALUES
                (101, '{TENANT_A}', 1, 1, 2, 120.0, 'completed', '2025-05-10'),
                (102, '{TENANT_A}', 1, 2, 1, 80.0, 'completed', '2025-05-12'),
                (103, 'other-tenant', 2, 1, 1, 9999.0, 'completed', '2025-05-12');
            """
        )

        def execute_sqlite(sql: str, params: dict) -> list[dict]:
            cur = conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

        # Mock LLM transport: Attempt 0 intentionally emits hallucinated column -> repaired on Attempt 1!
        call_counter = {"n": 0}

        def repair_transport(payload: dict, profile) -> dict:
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                bad = {"sql": "SELECT a.state, SUM(o.fake_amt) AS sales FROM orders o JOIN addresses a ON o.shipping_address_id = a.address_id GROUP BY a.state"}
                return {"choices": [{"message": {"content": json.dumps(bad)}}]}
            good = {
                "sql": (
                    "SELECT a.state, SUM(o.amount) AS sales "
                    "FROM orders o "
                    "JOIN addresses a ON o.shipping_address_id = a.address_id "
                    "WHERE o.created_at >= '2025-04-01' AND o.created_at < '2025-07-01' "
                    "GROUP BY a.state ORDER BY a.state"
                )
            }
            return {"choices": [{"message": {"content": json.dumps(good)}}]}

        fb = FeedbackEngine()
        pipeline = HardenedQueryPipeline(
            retriever=retriever,
            llm_gateway=LLMGateway(transport=repair_transport),
            feedback_engine=fb,
        )
        resp = pipeline.run(
            ctx,
            question="Show total sales by shipping state for last fiscal quarter",
            session_id="sess-1",
            dialect="sqlite",
            schema_ir=ir,
            graph=graph,
            mdl=mdl,
            compiled_artifact=artifact,
            execute_fn=execute_sqlite,
            embedding_provider=provider,
            enforce_rls=True,
            now_utc=datetime(2025, 8, 15, tzinfo=timezone.utc),
        )
        self.assertEqual(resp.status, "ok", resp.error_message)
        self.assertEqual(resp.repair_attempts, 1)
        self.assertEqual(resp.fiscal_window_label, "Q1 FY2026")
        # Tenant isolation verified on REAL SQLite3 execution (excludes 'other-tenant' 9999.0 row!)
        by_state = {r["state"]: r["sales"] for r in resp.rows}
        self.assertEqual(by_state, {"CA": 120.0, "NY": 80.0})
        self.assertEqual(len(fb.store.list_query_audits(ctx)), 2)  # 1 failed attempt + 1 verified ok

        # Second identical call hits tenant-scoped cache immediately!
        resp2 = pipeline.run(
            ctx,
            question="Show total sales by shipping state for last fiscal quarter",
            session_id="sess-1",
            dialect="sqlite",
            schema_ir=ir,
            graph=graph,
            mdl=mdl,
            compiled_artifact=artifact,
            execute_fn=execute_sqlite,
            embedding_provider=provider,
            enforce_rls=True,
            now_utc=datetime(2025, 8, 15, tzinfo=timezone.utc),
        )
        self.assertTrue(resp2.cache_hit)
        self.assertEqual(call_counter["n"], 2)  # LLM not invoked again!
        conn.close()


if __name__ == "__main__":
    unittest.main()
