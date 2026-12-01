"""Integration tests for M4.1–M4.2: MDL-to-Cube YAML Compiler & Multi-Fact Symmetric Aggregates."""

import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meridian_bi.cube_adapter import CubeCoreCompiler, CubeSQLRouter
from meridian_bi.engine import MultiDialectDDLParser, PKFKInferenceEngine, WeightedJoinGraph
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantics.composable_mdl import (
    EntitySpec,
    Layer2SemanticSpec,
    MetricSpec,
    SegmentSpec,
    SemanticCompiler,
)


class TestMilestone4CubeAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        ddl = """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            region TEXT NOT NULL,
            email TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            customer_id INTEGER NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE refunds (
            refund_id INTEGER PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            customer_id INTEGER NOT NULL,
            refund_amount REAL NOT NULL
        );
        """
        self.conn.executescript(ddl)
        self.t1 = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        self.t2 = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        self.conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?)",
            [
                (1, self.t1, "APAC", "a@acme.io"),
                (2, self.t2, "APAC", "b@other.io"),
            ],
        )
        # Customer 1 has 2 orders (100 + 200 = 300) AND 2 refunds (25 + 25 = 50).
        # Naive JOIN orders-customers-refunds would multiply 2x2 = 4 rows (600 orders, 100 refunds)!
        self.conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
            [
                (10, self.t1, 1, 100.0, "completed"),
                (11, self.t1, 1, 200.0, "completed"),
                (20, self.t2, 2, 9999.0, "completed"),
            ],
        )
        self.conn.executemany(
            "INSERT INTO refunds VALUES (?, ?, ?, ?)",
            [
                (100, self.t1, 1, 25.0),
                (101, self.t1, 1, 25.0),
                (200, self.t2, 2, 500.0),
            ],
        )
        self.conn.commit()

        self.ctx1 = TenantContext(tenant_id=self.t1)
        self.ctx2 = TenantContext(tenant_id=self.t2)
        self.ir = MultiDialectDDLParser().parse(ddl, tenant_id=self.t1, dialect="sqlite")
        inferred = PKFKInferenceEngine().infer(self.ir)
        self.graph = WeightedJoinGraph.from_schema_and_edges(self.ir, inferred.edges)

        self.l2 = Layer2SemanticSpec(
            tenant_id=self.t1,
            entities={
                "customer": EntitySpec("customer", "Customer", "main.customers", ("customer_id",)),
                "order": EntitySpec("order", "Order", "main.orders", ("order_id",)),
                "refund": EntitySpec("refund", "Refund", "main.refunds", ("refund_id",)),
            },
            segments={
                "completed_orders": SegmentSpec(
                    "completed_orders",
                    "Completed Orders",
                    "main.orders",
                    "main.orders.status = 'completed'",
                    ("main.orders.status",),
                )
            },
            metrics={
                "order_revenue": MetricSpec(
                    "order_revenue",
                    "Order Revenue",
                    "order",
                    "SUM(main.orders.amount)",
                    base_segments=("completed_orders",),
                    column_refs=("main.orders.amount",),
                ),
                "total_refunds": MetricSpec(
                    "total_refunds",
                    "Total Refunds",
                    "refund",
                    "SUM(main.refunds.refund_amount)",
                    column_refs=("main.refunds.refund_amount",),
                ),
            },
        )
        self.compiled = SemanticCompiler().compile(self.ir, self.graph, self.l2)

    def tearDown(self) -> None:
        self.conn.close()

    def test_cube_yaml_compiler_and_multi_fact_symmetric_aggregates(self) -> None:
        bundle = CubeCoreCompiler().compile(
            schema_ir=self.ir,
            join_graph=self.graph,
            layer2=self.l2,
            compiled_l3=self.compiled,
            pii_policies={"main.customers.email": "mask"},
        )
        cube_paths = {c.path: c for c in bundle.cubes}
        self.assertIn("cubes/order.yml", cube_paths)
        self.assertIn("cubes/refund.yml", cube_paths)
        self.assertIn("cubes/customer.yml", cube_paths)
        self.assertIn("contextToAppId", bundle.cube_js_security_config)

        # Verify PII column email has public: false
        cust_dims = cube_paths["cubes/customer.yml"].parsed["cubes"][0]["dimensions"]
        email_dim = next(d for d in cust_dims if d["name"] == "email")
        self.assertFalse(email_dim["public"])

        # Execute multi-fact chasm query via CubeSQLRouter on live SQLite3
        router = CubeSQLRouter()
        res = router.execute(
            ctx=self.ctx1,
            bundle=bundle,
            measure_ids=["order_revenue", "total_refunds"],
            group_by_col="main.customers.region",
            layer2=self.l2,
            compiled_l3=self.compiled,
            execute_sql_fn=lambda sql: [dict(r) for r in self.conn.execute(sql).fetchall()],
            isolation_mode="pooled_shared_db",
        )
        self.assertEqual(res.serving_mode, "cube_adapter")
        self.assertEqual(len(res.rows), 1)
        # Exact symmetric aggregate result: 300.0 orders & 50.0 refunds (ZERO fan-out, ZERO tenant 2 leak!)
        self.assertEqual(res.rows[0]["region"], "APAC")
        self.assertEqual(res.rows[0]["order_revenue"], 300.0)
        self.assertEqual(res.rows[0]["total_refunds"], 50.0)

        # Cross-tenant bundle access must be blocked
        with self.assertRaises(PermissionError):
            router.execute(
                ctx=self.ctx2,
                bundle=bundle,
                measure_ids=["order_revenue"],
                group_by_col="customers.region",
                layer2=self.l2,
                compiled_l3=self.compiled,
            )


if __name__ == "__main__":
    unittest.main()
