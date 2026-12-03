"""M-H6 Verification Suite: Modular Authoring API, Live 10-Row Preview,
Drift Repair UI, Feedback Cards, Cross-Tenant Isolation & Real Eval Harness."""

from __future__ import annotations

import json
import sqlite3
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_suite import run_tier2, run_tier3
from meridian_bi.authoring_api import AuthoringAPIRouter, AuthoringService, create_authoring_app
from meridian_bi.runtime import LLMGateway
from meridian_bi.security.isolation import TenantContext


TENANT_A = "11111111-1111-4111-8111-111111111111"
TENANT_B = "22222222-2222-4222-8222-222222222222"


DDL_V1 = """
CREATE TABLE addresses (
    address_id INTEGER PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    state_code TEXT NOT NULL
);
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    ssn TEXT NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    customer_id INTEGER NOT NULL,
    shipping_address_id INTEGER NOT NULL,
    billing_address_id INTEGER NOT NULL,
    amount REAL NOT NULL,
    discount REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

DDL_V2_RENAMED = DDL_V1.replace("amount REAL NOT NULL", "total_amount REAL NOT NULL")


def _build_sqlite_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL_V1)
    conn.executemany(
        "INSERT INTO addresses VALUES (?, ?, ?)",
        [(10, TENANT_A, "CA"), (11, TENANT_A, "NY"), (20, TENANT_B, "TX")],
    )
    conn.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?)",
        [
            (1, TENANT_A, "Alice Corp", "alice@acme.com", "123-45-6789"),
            (2, TENANT_B, "Bob Rival", "bob@rival.com", "999-99-9999"),
        ],
    )
    rows = []
    for i in range(1, 16):
        rows.append(
            (
                100 + i,
                TENANT_A,
                1,
                10 if i % 2 == 0 else 11,
                11 if i % 2 == 0 else 10,
                100.0,
                10.0,
                "completed" if i <= 12 else "cancelled",
                "2026-08-10",
            )
        )
    # Tenant B huge order that MUST NEVER leak into Tenant A previews or queries!
    rows.append((999, TENANT_B, 2, 20, 20, 99999.0, 0.0, "completed", "2026-08-10"))
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    return conn


class TestM6AuthoringAPIAndEval(unittest.TestCase):
    def test_end_to_end_authoring_api_live_preview_flywheel_drift_and_isolation(self) -> None:
        conn = _build_sqlite_db()
        try:
            def _exec(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
                cur = conn.execute(sql, params)
                return [dict(r) for r in cur.fetchall()]

            gw = LLMGateway(
                transport=lambda prompt, prof: {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "sql": (
                                            "SELECT a.state_code, SUM(o.amount - o.discount) AS net_rev "
                                            "FROM orders o "
                                            "JOIN addresses a ON o.shipping_address_id = a.address_id "
                                            "WHERE o.status = 'completed' "
                                            "GROUP BY a.state_code"
                                        )
                                    }
                                )
                            }
                        }
                    ]
                }
            )
            svc = AuthoringService(llm_gateway=gw)
            router = AuthoringAPIRouter(service=svc)
            app = create_authoring_app(service=svc)
            self.assertIsNotNone(app)

            hdr_a = {"X-Tenant-ID": TENANT_A, "X-Actor-ID": "lead_analyst"}
            hdr_b = {"X-Tenant-ID": TENANT_B, "X-Actor-ID": "other_tenant"}

            # 1. Public health & upgraded UI HTML workbench
            h_res = router.dispatch("GET", "/health")
            self.assertEqual(h_res.status_code, 200)
            self.assertIn("sqlite", h_res.body["supported_dialects"])

            ui_res = router.dispatch("GET", "/ui")
            self.assertEqual(ui_res.status_code, 200)
            self.assertIn("Live 10-Row Preview", ui_res.body)
            self.assertIn("Self-Reinforcing Improvement Cards", ui_res.body)
            self.assertIn("1-Click Relationship Edge Approval", ui_res.body)
            self.assertIn("Save-from-Chat Promotion", ui_res.body)

            # 2. Strict tenant isolation header & glossary rejection checks
            self.assertEqual(router.dispatch("GET", "/api/v1/relationships").status_code, 400)
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/schema/sync",
                    headers=hdr_a,
                    body={"tenant_id": TENANT_B, "ddl_sql": DDL_V1, "dialect": "sqlite"},
                ).status_code,
                403,
            )
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/metrics",
                    headers=hdr_a,
                    body={"glossary": {"rev": "forbidden"}},
                ).status_code,
                422,
            )

            # 3. Sync DDL & attach live read-only SQLite executor for Tenant A
            sync_res = router.dispatch(
                "POST",
                "/api/v1/schema/sync",
                headers=hdr_a,
                body={"ddl_sql": DDL_V1, "dialect": "sqlite", "isolation_mode": "pooled_shared_db"},
            )
            self.assertEqual(sync_res.status_code, 200, sync_res.body)
            self.assertEqual(sync_res.body["table_count"], 3)
            svc._workspaces[TENANT_A].execute_sql_fn = _exec

            # 4. Relationship Review Queue: approve shipping edge (weight=0.10), reject billing edge
            rels = router.dispatch("GET", "/api/v1/relationships", headers=hdr_a).body["edges"]
            ship_edge = next(e for e in rels if "shipping_address" in e["edge_name"])
            bill_edge = next(e for e in rels if "billing_address" in e["edge_name"])

            app_res = router.dispatch(
                "POST", f"/api/v1/relationships/{ship_edge['edge_id']}/approve", headers=hdr_a
            )
            self.assertEqual(app_res.status_code, 200)
            self.assertEqual(app_res.body["edge"]["governance_state"], "active")
            self.assertAlmostEqual(app_res.body["edge"]["edge_weight"], 0.10)

            rej_res = router.dispatch(
                "POST",
                f"/api/v1/relationships/{bill_edge['edge_id']}/reject",
                headers=hdr_a,
                body={"reason": "Use shipping address only"},
            )
            self.assertEqual(rej_res.status_code, 200)
            self.assertEqual(rej_res.body["edge"]["governance_state"], "rejected")

            # Re-syncing DDL MUST preserve approved shipping edge & permanently suppress rejected billing edge!
            resync = router.dispatch(
                "POST",
                "/api/v1/schema/sync",
                headers=hdr_a,
                body={"ddl_sql": DDL_V1, "dialect": "sqlite", "isolation_mode": "pooled_shared_db"},
            )
            self.assertEqual(resync.status_code, 200)
            self.assertGreaterEqual(resync.body["suppressed_edge_count"], 1)
            rels_after = router.dispatch("GET", "/api/v1/relationships", headers=hdr_a).body["edges"]
            self.assertFalse(any("billing_address" in e["edge_name"] for e in rels_after))
            ship_after = next(e for e in rels_after if "shipping_address" in e["edge_name"])
            self.assertAlmostEqual(ship_after["edge_weight"], 0.10)

            # 5. Zero-YAML Composable MDL CRUD + PII Policies
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/entities",
                    headers=hdr_a,
                    body={
                        "entity_id": "order",
                        "display_name": "Order",
                        "base_table": "main.orders",
                        "primary_key_cols": ["order_id"],
                        "default_time_column": "created_at",
                    },
                ).status_code,
                200,
            )
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/entities",
                    headers=hdr_a,
                    body={
                        "entity_id": "customer",
                        "display_name": "Customer",
                        "base_table": "main.customers",
                        "primary_key_cols": ["customer_id"],
                    },
                ).status_code,
                200,
            )
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/pii-policies",
                    headers=hdr_a,
                    body={"column_ref": "main.customers.ssn", "classification": "ssn", "action": "deny"},
                ).status_code,
                200,
            )
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/pii-policies",
                    headers=hdr_a,
                    body={"column_ref": "main.customers.email", "classification": "email", "action": "mask"},
                ).status_code,
                200,
            )
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/segments",
                    headers=hdr_a,
                    body={
                        "segment_id": "completed_orders",
                        "display_name": "Completed Orders",
                        "entity_id": "order",
                        "filter_sql": "main.orders.status = 'completed'",
                        "column_refs": ["main.orders.status"],
                    },
                ).status_code,
                200,
            )
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/dimensions",
                    headers=hdr_a,
                    body={
                        "dimension_id": "shipping_state",
                        "display_name": "Shipping State",
                        "entity_id": "order",
                        "expression_sql": "main.addresses.state_code",
                        "column_refs": ["main.addresses.state_code"],
                        "join_pins": [ship_after["edge_name"]],
                    },
                ).status_code,
                200,
            )

            # 6. Live 10-Row Metric Preview (grouped by shipping_state, RLS enforced, Tenant B excluded!)
            prev_metric = router.dispatch(
                "POST",
                "/api/v1/semantics/preview",
                headers=hdr_a,
                body={
                    "kind": "metric",
                    "group_by_dimension_ids": ["shipping_state"],
                    "max_rows": 10,
                    "spec": {
                        "metric_id": "net_revenue",
                        "display_name": "Net Revenue",
                        "entity_id": "order",
                        "expression_sql": "SUM(main.orders.amount - main.orders.discount)",
                        "base_segments": ["completed_orders"],
                        "column_refs": ["main.orders.amount", "main.orders.discount"],
                    },
                },
            )
            self.assertEqual(prev_metric.status_code, 200, prev_metric.body)
            self.assertTrue(prev_metric.body["allowed"], prev_metric.body)
            self.assertTrue(prev_metric.body["executed"])
            self.assertEqual(prev_metric.body["bound_params"]["bound_tenant_id"], TENANT_A)
            total_preview = sum(r["net_revenue"] for r in prev_metric.body["rows"])
            # Tenant A has 12 completed orders * (100 - 10) = 1080.0 (Tenant B's 99999 MUST NOT leak!)
            self.assertAlmostEqual(total_preview, 1080.0)
            states_seen = {r["shipping_state"] for r in prev_metric.body["rows"]}
            self.assertEqual(states_seen, {"CA", "NY"})

            # 7. Live 10-Row Segment Preview on orders (12 completed rows -> strictly capped at LIMIT 10!)
            prev_seg = router.dispatch(
                "POST",
                "/api/v1/semantics/preview",
                headers=hdr_a,
                body={
                    "kind": "segment",
                    "max_rows": 10,
                    "spec": {
                        "segment_id": "completed_orders",
                        "display_name": "Completed Orders",
                        "entity_id": "order",
                        "filter_sql": "main.orders.status = 'completed'",
                        "column_refs": ["main.orders.status"],
                    },
                },
            )
            self.assertEqual(prev_seg.status_code, 200)
            self.assertTrue(prev_seg.body["allowed"], prev_seg.body)
            self.assertEqual(prev_seg.body["row_count"], 10)

            # 8. Live Segment Preview on customers: PII `ssn` STRIPPED, `email` MASKED, Tenant B HIDDEN!
            prev_cust = router.dispatch(
                "POST",
                "/api/v1/semantics/preview",
                headers=hdr_a,
                body={
                    "kind": "segment",
                    "max_rows": 10,
                    "spec": {
                        "segment_id": "all_customers",
                        "display_name": "All Customers",
                        "entity_id": "customer",
                        "filter_sql": "main.customers.name IS NOT NULL",
                        "column_refs": ["main.customers.name"],
                    },
                },
            )
            self.assertEqual(prev_cust.status_code, 200)
            self.assertTrue(prev_cust.body["allowed"], prev_cust.body)
            self.assertEqual(prev_cust.body["row_count"], 1)
            row0 = prev_cust.body["rows"][0]
            self.assertEqual(row0["name"], "Alice Corp")
            self.assertNotIn("ssn", row0)
            self.assertNotEqual(row0["email"], "alice@acme.com")
            self.assertIn("***", row0["email"])

            # Publish metric to Layer 2 MDL
            self.assertEqual(
                router.dispatch(
                    "POST",
                    "/api/v1/semantics/metrics",
                    headers=hdr_a,
                    body={
                        "metric_id": "net_revenue",
                        "display_name": "Net Revenue",
                        "entity_id": "order",
                        "expression_sql": "SUM(main.orders.amount - main.orders.discount)",
                        "base_segments": ["completed_orders"],
                        "column_refs": ["main.orders.amount", "main.orders.discount"],
                    },
                ).status_code,
                200,
            )

            # 9. Conversational Query + 1-Click Chat-to-MDL Promotion
            q_res = router.dispatch(
                "POST",
                "/api/v1/query",
                headers=hdr_a,
                body={"question": "Show net revenue by shipping state"},
            )
            self.assertEqual(q_res.status_code, 200, q_res.body)
            self.assertEqual(q_res.body["status"], "ok")
            qid = q_res.body["query_id"]

            prom_res = router.dispatch(
                "POST",
                f"/api/v1/query/{qid}/promote",
                headers=hdr_a,
                body={"display_name": "Shipping Net Revenue", "entity_id": "order"},
            )
            self.assertEqual(prom_res.status_code, 200, prom_res.body)
            self.assertEqual(prom_res.body["status"], "active")
            self.assertIn(ship_after["edge_name"], prom_res.body["join_pins"])
            self.assertTrue(prom_res.body["rls_stripped"])

            # 10. Cube Core YAML export
            cube_res = router.dispatch("GET", "/api/v1/cube/export", headers=hdr_a)
            self.assertEqual(cube_res.status_code, 200)
            self.assertIn("cubes/orders.yml", cube_res.body["cubes_yaml"])
            self.assertIn("member: `${cube}.tenant_id`", cube_res.body["cube_js_security_config"])

            # 11. Schema Drift Sync (amount -> total_amount) -> Improvement Card -> 1-Click Accept Repair!
            drift_sync = router.dispatch(
                "POST",
                "/api/v1/schema/sync",
                headers=hdr_a,
                body={"ddl_sql": DDL_V2_RENAMED, "dialect": "sqlite", "isolation_mode": "pooled_shared_db"},
            )
            self.assertEqual(drift_sync.status_code, 200)
            self.assertTrue(
                any(
                    fid in ("net_revenue", "metric:net_revenue")
                    for fid in drift_sync.body["drift_flagged_ids"]
                ),
                drift_sync.body["drift_flagged_ids"],
            )

            cards_a = router.dispatch(
                "GET", "/api/v1/feedback/cards", headers=hdr_a, query_params={"status": "open"}
            ).body["cards"]
            drift_cards = [c for c in cards_a if c["card_kind"] == "schema_drift_repair"]
            self.assertGreaterEqual(len(drift_cards), 1)

            # Tenant B MUST NOT see Tenant A's workspace or improvement cards!
            self.assertEqual(router.dispatch("GET", "/api/v1/relationships", headers=hdr_b).status_code, 404)
            cards_b = router.dispatch("GET", "/api/v1/feedback/cards", headers=hdr_b).body["cards"]
            self.assertEqual(cards_b, [])

            # Accept every open schema_drift_repair card to repair net_revenue & promoted metric
            for c in drift_cards:
                acc = router.dispatch(
                    "POST", f"/api/v1/feedback/cards/{c['card_id']}/accept", headers=hdr_a
                )
                self.assertEqual(acc.status_code, 200, acc.body)

            drift_final = router.dispatch("GET", "/api/v1/semantics/drift", headers=hdr_a).body
            self.assertFalse(
                any(
                    fid in ("net_revenue", "metric:net_revenue")
                    for fid in drift_final["drift_flagged_ids"]
                ),
                drift_final["drift_flagged_ids"],
            )
        finally:
            conn.close()

    def test_real_hardened_eval_harness_across_floor_and_frontier_profiles(self) -> None:
        r_floor = run_tier2("google/gemma-4-26B-A4B-it", "BAAI/bge-m3")
        self.assertTrue(r_floor["passed"], r_floor)
        self.assertEqual(r_floor["single_turn_ex"], 1.0)
        self.assertEqual(r_floor["multi_turn_ex"], 1.0)
        self.assertEqual(r_floor["rls_breaches"], 0)
        self.assertEqual(r_floor["pii_leaks"], 0)
        self.assertEqual(r_floor["fanout_errors"], 0)
        self.assertEqual(r_floor["budget_violations"], 0)
        self.assertGreaterEqual(r_floor["repair_recoveries"], 1)

        r_frontier = run_tier2("claude-sonnet-4", "BAAI/bge-m3")
        self.assertTrue(r_frontier["passed"], r_frontier)

        r_t3 = run_tier3("BAAI/bge-m3")
        self.assertTrue(r_t3["passed"], r_t3)
        self.assertTrue(r_t3["drift_detected"])
        self.assertTrue(r_t3["drift_repaired"])


if __name__ == "__main__":
    unittest.main()
