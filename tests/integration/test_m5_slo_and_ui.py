"""Integration tests for M5: 3-Tier Eval Harness, Tenant Modeling UI & P95 SLO Benchmark."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.benchmark_slo import run_slo_benchmark
from eval.run_suite import run_tier2, run_tier3
from meridian_bi.engine import MultiDialectDDLParser, PKFKInferenceEngine
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantics.composable_mdl import EntitySpec, Layer2SemanticSpec
from meridian_bi.ui import TenantModelingController


class TestMilestone5SLOAndUI(unittest.TestCase):
    def test_cross_model_eval_tier2_and_tier3(self) -> None:
        r_gemma = run_tier2("google/gemma-4-26B-A4B-it", "BAAI/bge-m3")
        self.assertTrue(r_gemma["passed"], r_gemma)
        self.assertGreaterEqual(r_gemma["single_turn_ex"], 0.88)
        self.assertGreaterEqual(r_gemma["multi_turn_ex"], 0.84)
        self.assertEqual(r_gemma["rls_breaches"], 0)

        r_gemini = run_tier2("gemini-2.5-pro", "gemini-embedding-001")
        self.assertTrue(r_gemini["passed"], r_gemini)

        r_t3 = run_tier3("BAAI/bge-m3")
        self.assertTrue(r_t3["passed"], r_t3)

    def test_tenant_modeling_ui_controller_and_html(self) -> None:
        html_path = ROOT / "meridian_bi" / "ui" / "index.html"
        self.assertTrue(html_path.exists())
        html = html_path.read_text(encoding="utf-8")
        self.assertIn("1-Click Relationship Edge Approval", html)
        self.assertIn("Save-from-Chat Promotion", html)

        tid = "11111111-1111-1111-1111-111111111111"
        ctx = TenantContext(tenant_id=tid)
        ddl = """
        CREATE TABLE customers (customer_id INT PRIMARY KEY, name TEXT);
        CREATE TABLE orders (order_id INT PRIMARY KEY, customer_id INT, amount NUMERIC, status TEXT);
        """
        ir = MultiDialectDDLParser().parse(ddl, tenant_id=tid, dialect="postgres")
        inferred = PKFKInferenceEngine().infer(ir)
        l2 = Layer2SemanticSpec(
            tenant_id=tid,
            entities={"orders": EntitySpec("orders", "Order", "public.orders", ("order_id",))},
        )
        ctrl = TenantModelingController()
        ctrl.register_workspace(ctx, ir, inferred.edges, l2)

        rels = ctrl.list_relationships(ctx)
        self.assertGreaterEqual(len(rels), 1)
        updated = ctrl.set_edge_status(ctx, rels[0]["edge_id"], "active")
        self.assertEqual(updated["status"], "active")

        m = ctrl.upsert_metric(
            ctx,
            metric_id="gross_rev",
            name="Gross Revenue",
            entity_id="orders",
            formula_sql="SUM(public.orders.amount)",
            column_refs=("public.orders.amount",),
        )
        self.assertEqual(m["status"], "active")

        promoted = ctrl.promote_from_chat(
            ctx,
            metric_id="completed_rev",
            display_name="Completed Revenue",
            verified_sql="SELECT SUM(o.amount) FROM public.orders o WHERE o.status = 'completed'",
            entity_id="orders",
        )
        self.assertEqual(promoted["status"], "active")
        alerts = ctrl.get_drift_alerts(ctx)
        self.assertEqual(alerts["drift_flagged_ids"], [])

    def test_p95_latency_slo_at_30_concurrency(self) -> None:
        slo = run_slo_benchmark(concurrency=30, requests_per_worker=2)
        self.assertTrue(slo["passed"], slo)
        self.assertLessEqual(slo["p95_cache_miss_ms"], 3800.0)
        self.assertLessEqual(slo["p95_cache_hit_ms"], 80.0)


if __name__ == "__main__":
    unittest.main()
