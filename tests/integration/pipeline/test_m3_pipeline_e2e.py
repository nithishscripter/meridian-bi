"""End-to-End Integration Test for Milestone 3 Online Pipeline (M3.1–M3.5) with live SQLite3."""

import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meridian_bi.engine import MultiDialectDDLParser, PKFKInferenceEngine, WeightedJoinGraph
from meridian_bi.models.registry import DeterministicHashEmbeddingProvider, ModelProfileResolver
from meridian_bi.retrieval.hybrid_index import TenantHybridRetriever
from meridian_bi.runtime import LLMGateway, MeridianQueryPipeline
from meridian_bi.security.isolation import TenantContext, TenantScopedCache
from meridian_bi.semantics.composable_mdl import (
    EntitySpec,
    Layer2SemanticSpec,
    MetricSpec,
    SegmentSpec,
    SemanticCompiler,
)


class TestMilestone3PipelineE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        ddl = """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            name TEXT NOT NULL,
            segment TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            customer_id INTEGER NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
        self.conn.executescript(ddl)
        self.t1 = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        self.t2 = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        self.conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?)",
            [
                (1, self.t1, "Acme", "ENT"),
                (2, self.t2, "OtherCo", "ENT"),
            ],
        )
        self.conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
            [
                (101, self.t1, 1, 500.0, "completed", "2026-09-10"),
                (102, self.t1, 1, 300.0, "completed", "2026-09-15"),
                (201, self.t2, 2, 9999.0, "completed", "2026-09-12"),
            ],
        )
        self.conn.commit()

        self.ctx1 = TenantContext(tenant_id=self.t1)
        self.ctx2 = TenantContext(tenant_id=self.t2)
        self.ir = MultiDialectDDLParser().parse(ddl, tenant_id=self.t1, dialect="sqlite")
        inferred = PKFKInferenceEngine().infer(self.ir)
        self.graph = WeightedJoinGraph.from_schema_and_edges(self.ir, inferred.edges)

        l2 = Layer2SemanticSpec(
            tenant_id=self.t1,
            entities={"order": EntitySpec("order", "Order", "orders", ("order_id",))},
            segments={
                "completed_orders": SegmentSpec(
                    "completed_orders", "Completed Orders", "orders", "orders.status = 'completed'", ("orders.status",)
                )
            },
            metrics={
                "net_revenue": MetricSpec(
                    "net_revenue",
                    "Net Revenue",
                    "order",
                    "SUM(orders.amount)",
                    base_segments=("completed_orders",),
                    column_refs=("orders.amount",),
                )
            },
        )
        self.compiled = SemanticCompiler().compile(self.ir, self.graph, l2)
        self.emb = DeterministicHashEmbeddingProvider(dimensions=256)
        self.retriever = TenantHybridRetriever()
        self.retriever.index_cards(self.ctx1, self.compiled.retrieval_cards, provider=self.emb)
        self.profile = ModelProfileResolver().resolve("google/gemma-4-26B-A4B-it", provider="vllm")

    def tearDown(self) -> None:
        self.conn.close()

    def test_surgical_repair_rls_execution_multiturn_and_cache_hit(self) -> None:
        calls = {"n": 0}

        def _mock_llm(payload, prof):
            calls["n"] += 1
            if calls["n"] == 1:
                # 1st attempt: hallucinated column -> should trigger surgical repair loop!
                return {
                    "choices": [
                        {"message": {"content": '{"sql": "SELECT SUM(o.bad_col) AS rev FROM orders o"}'}}
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "content": '<|channel>thought\nFixed column name.<channel|>{"sql": "SELECT SUM(o.amount) AS rev FROM orders o WHERE o.status = \'completed\'"}'
                        }
                    }
                ]
            }

        def _exec(sql: str):
            cur = self.conn.execute(sql)
            return [dict(r) for r in cur.fetchall()]

        cache = TenantScopedCache()
        pipeline = MeridianQueryPipeline(cache=cache)
        gateway = LLMGateway(transport=_mock_llm)

        # Turn 1: miss -> repair (1 retry) -> pooled_shared_db RLS injection -> live SQLite3 execution
        res1 = pipeline.run(
            ctx=self.ctx1,
            question="What is net revenue?",
            profile=self.profile,
            schema_ir=self.ir,
            join_graph=self.graph,
            compiled_semantics=self.compiled,
            retriever=self.retriever,
            llm_gateway=gateway,
            dialect="sqlite",
            session_id="sess-1",
            isolation_mode="pooled_shared_db",
            execute_sql_fn=_exec,
        )
        self.assertEqual(res1.status, "ok", res1.error_message)
        self.assertFalse(res1.cache_hit)
        self.assertEqual(res1.repair_attempts, 1)
        # Tenant 1 has 500 + 300 = 800 (NOT 9999 from Tenant 2!)
        self.assertEqual(res1.rows[0]["rev"], 800.0)
        self.assertIn(f"tenant_id = '{self.t1}'", res1.sql or "")

        # Repeat exact question -> semantic cache hit (no LLM call)
        prev_calls = calls["n"]
        res_cached = pipeline.run(
            ctx=self.ctx1,
            question="What is net revenue?",
            profile=self.profile,
            schema_ir=self.ir,
            join_graph=self.graph,
            compiled_semantics=self.compiled,
            retriever=self.retriever,
            llm_gateway=gateway,
            dialect="sqlite",
            session_id="sess-1",
            isolation_mode="pooled_shared_db",
            execute_sql_fn=_exec,
        )
        self.assertTrue(res_cached.cache_hit)
        self.assertEqual(calls["n"], prev_calls)
        self.assertEqual(res_cached.rows[0]["rev"], 800.0)

        # Multi-turn follow-up: patches ConversationStateLedger time_grain="week"
        res_turn2 = pipeline.run(
            ctx=self.ctx1,
            question="Now break that down by week",
            profile=self.profile,
            schema_ir=self.ir,
            join_graph=self.graph,
            compiled_semantics=self.compiled,
            retriever=self.retriever,
            llm_gateway=gateway,
            dialect="sqlite",
            session_id="sess-1",
            isolation_mode="pooled_shared_db",
            execute_sql_fn=_exec,
        )
        self.assertEqual(res_turn2.status, "ok")
        state = pipeline.state_ledger.get_or_create(self.ctx1, "sess-1")
        self.assertEqual(state.time_grain, "week")
        self.assertGreaterEqual(state.turn_count, 2)


if __name__ == "__main__":
    unittest.main()
