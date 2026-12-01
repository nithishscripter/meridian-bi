"""Unit tests for M3.1–M3.5: Adaptive M-Schema Packer, LLM Gateway, 6-Check AST Gatekeeper, Cost Dry-Run & Empty-Result Diagnostics."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meridian_bi.engine.join_graph import WeightedJoinGraph
from meridian_bi.engine.schema_ir import (
    CanonicalSchemaIR,
    ColumnIR,
    ColumnStats,
    JoinEdge,
    TableIR,
    TypeFamily,
)
from meridian_bi.guardrails import (
    DialectCostDryRunner,
    EmptyResultDiagnosticAnalyzer,
    SQLASTGatekeeper,
)
from meridian_bi.models.registry import ModelProfileResolver
from meridian_bi.runtime import AdaptiveMSchemaPacker, GoldenSQLExample, LLMGateway
from meridian_bi.security.isolation import TenantContext


def _build_500_table_ir(tenant_id: str) -> CanonicalSchemaIR:
    tables = [
        TableIR(
            fqn="public.orders",
            role_hint="fact",
            est_rows=100_000,
            inferred_pk_columns=["order_id"],
            rls_column="tenant_id",
            columns=[
                ColumnIR(name="order_id", raw_type="BIGINT", type_family=TypeFamily.INT, is_explicit_pk=True),
                ColumnIR(name="tenant_id", raw_type="UUID", type_family=TypeFamily.UUID),
                ColumnIR(name="customer_id", raw_type="BIGINT", type_family=TypeFamily.INT),
                ColumnIR(name="amount", raw_type="NUMERIC", type_family=TypeFamily.DECIMAL),
                ColumnIR(name="status", raw_type="TEXT", type_family=TypeFamily.STRING, check_enum_values=["completed", "pending", "refunded"]),
                ColumnIR(name="created_at", raw_type="TIMESTAMPTZ", type_family=TypeFamily.TIMESTAMP, stats=ColumnStats(min_val="2025-01-01", max_val="2026-10-01")),
            ],
        ),
        TableIR(
            fqn="public.customers",
            role_hint="dimension",
            est_rows=10_000,
            inferred_pk_columns=["customer_id"],
            rls_column="tenant_id",
            columns=[
                ColumnIR(name="customer_id", raw_type="BIGINT", type_family=TypeFamily.INT, is_explicit_pk=True),
                ColumnIR(name="tenant_id", raw_type="UUID", type_family=TypeFamily.UUID),
                ColumnIR(name="email", raw_type="TEXT", type_family=TypeFamily.STRING),
                ColumnIR(name="tax_id", raw_type="TEXT", type_family=TypeFamily.STRING),
                ColumnIR(name="region", raw_type="TEXT", type_family=TypeFamily.STRING),
            ],
        ),
        TableIR(
            fqn="public.refunds",
            role_hint="fact",
            est_rows=5_000,
            inferred_pk_columns=["refund_id"],
            rls_column="tenant_id",
            columns=[
                ColumnIR(name="refund_id", raw_type="BIGINT", type_family=TypeFamily.INT, is_explicit_pk=True),
                ColumnIR(name="tenant_id", raw_type="UUID", type_family=TypeFamily.UUID),
                ColumnIR(name="customer_id", raw_type="BIGINT", type_family=TypeFamily.INT),
                ColumnIR(name="refund_amount", raw_type="NUMERIC", type_family=TypeFamily.DECIMAL),
            ],
        ),
    ]
    for i in range(497):
        tables.append(
            TableIR(
                fqn=f"public.extra_tbl_{i}",
                role_hint="dimension",
                est_rows=100,
                inferred_pk_columns=["id"],
                columns=[
                    ColumnIR(name="id", raw_type="INT", type_family=TypeFamily.INT, is_explicit_pk=True),
                    ColumnIR(name=f"col_{i}", raw_type="TEXT", type_family=TypeFamily.STRING),
                ],
            )
        )
    return CanonicalSchemaIR(
        tenant_id=tenant_id,
        dialect="postgres",
        source_mode="live_db",
        tables=tables,
    )


class TestMilestone3GuardrailsAndPacker(unittest.TestCase):
    def setUp(self) -> None:
        self.tid = "11111111-1111-1111-1111-111111111111"
        self.ctx = TenantContext(tenant_id=self.tid)
        self.ir = _build_500_table_ir(self.tid)
        self.resolver = ModelProfileResolver()
        self.packer = AdaptiveMSchemaPacker()
        self.gatekeeper = SQLASTGatekeeper()

    def test_adaptive_m_schema_packer_respects_budget_across_500_tables(self) -> None:
        gemma_profile = self.resolver.resolve("google/gemma-4-26B-A4B-it", provider="vllm")
        gemini_profile = self.resolver.resolve("gemini-2.5-pro", provider="gemini")

        golden = [
            GoldenSQLExample(question=f"q{i}", sql=f"SELECT COUNT(*) FROM public.orders -- {i}")
            for i in range(6)
        ]
        policies = {"public.customers.tax_id": "deny", "public.customers.email": "mask"}

        packed_floor = self.packer.pack(
            question="Show total revenue by customer region",
            profile=gemma_profile,
            schema_ir=self.ir,
            dialect="postgres",
            golden_examples=golden,
            pii_policies=policies,
        )
        self.assertLessEqual(packed_floor.total_estimated_tokens, gemma_profile.effective_prompt_budget)
        self.assertLessEqual(len(packed_floor.included_tables), 6)
        self.assertIn("public.customers.tax_id", packed_floor.pii_denied_columns)
        self.assertNotIn("tax_id", packed_floor.render_full_prompt())

        packed_frontier = self.packer.pack(
            question="Show total revenue by customer region",
            profile=gemini_profile,
            schema_ir=self.ir,
            dialect="postgres",
            golden_examples=golden,
            pii_policies=policies,
        )
        self.assertLessEqual(packed_frontier.total_estimated_tokens, gemini_profile.effective_prompt_budget)
        self.assertGreaterEqual(len(packed_frontier.included_tables), len(packed_floor.included_tables))

    def test_llm_gateway_adapts_reasoning_and_structured_output_across_providers(self) -> None:
        gemma_p = self.resolver.resolve("google/gemma-4-26B-A4B-it", provider="vllm")
        qwen_p = self.resolver.resolve("Qwen/Qwen3-32B", provider="vllm")
        claude_p = self.resolver.resolve("claude-sonnet-4", provider="anthropic")

        packed = self.packer.pack(
            question="Count orders",
            profile=gemma_p,
            schema_ir=self.ir,
            dialect="postgres",
        )

        # Gemma 4 <|channel>thought + trailing comma JSON repair
        gw_gemma = LLMGateway(
            transport=lambda payload, prof: {
                "choices": [
                    {
                        "message": {
                            "content": '<|channel>thought\nNeed orders count.<channel|>\n```json\n{"sql": "SELECT COUNT(*) FROM public.orders", "tables_used": ["public.orders"],}\n```'
                        }
                    }
                ]
            }
        )
        resp_gemma = gw_gemma.generate(packed, gemma_p)
        self.assertEqual(resp_gemma.reasoning_trace, "Need orders count.")
        self.assertEqual(resp_gemma.output.sql, "SELECT COUNT(*) FROM public.orders")
        self.assertIn("guided_json", resp_gemma.request_payload)

        # Qwen3 <think> tags
        gw_qwen = LLMGateway(
            transport=lambda payload, prof: {
                "choices": [
                    {
                        "message": {
                            "content": '<think>Checking orders table</think>{"sql": "SELECT COUNT(*) FROM public.orders"}'
                        }
                    }
                ]
            }
        )
        resp_qwen = gw_qwen.generate(packed, qwen_p)
        self.assertEqual(resp_qwen.reasoning_trace, "Checking orders table")
        self.assertEqual(resp_qwen.output.sql, "SELECT COUNT(*) FROM public.orders")

        # Anthropic tool_use + cache_control
        gw_claude = LLMGateway(
            transport=lambda payload, prof: {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "emit_sql",
                        "input": {"sql": "SELECT COUNT(*) FROM public.orders", "tables_used": ["public.orders"]},
                    }
                ]
            }
        )
        resp_claude = gw_claude.generate(packed, claude_p)
        self.assertEqual(resp_claude.output.sql, "SELECT COUNT(*) FROM public.orders")
        self.assertEqual(resp_claude.request_payload["system"][0]["cache_control"], {"type": "ephemeral"})

    def test_ast_gatekeeper_six_checks_rls_pii_chasm_and_limit(self) -> None:
        policies = {"public.customers.tax_id": "deny", "public.customers.email": "mask"}

        # 1. Read-only blocks DML/DDL & stacked statements
        r_drop = self.gatekeeper.validate_and_rewrite(
            "DROP TABLE public.orders", self.ctx, self.ir
        )
        self.assertFalse(r_drop.passed)
        self.assertEqual(r_drop.checks[0].check_name, "read_only")

        r_stack = self.gatekeeper.validate_and_rewrite(
            "SELECT 1 FROM public.orders; DELETE FROM public.orders", self.ctx, self.ir
        )
        self.assertFalse(r_stack.passed)

        # 2. Catalog verification blocks hallucinated column
        r_bad_col = self.gatekeeper.validate_and_rewrite(
            "SELECT o.non_existent_col FROM public.orders o", self.ctx, self.ir
        )
        self.assertFalse(r_bad_col.passed)
        self.assertIn("non_existent_col", r_bad_col.repair_hint or "")

        # 3. PII deny blocks tax_id; PII mask rewrites email
        r_deny = self.gatekeeper.validate_and_rewrite(
            "SELECT c.tax_id FROM public.customers c",
            self.ctx,
            self.ir,
            pii_policies=policies,
        )
        self.assertFalse(r_deny.passed)

        r_mask_and_rls = self.gatekeeper.validate_and_rewrite(
            "SELECT c.email, o.amount FROM public.orders o JOIN public.customers c ON o.customer_id = c.customer_id",
            self.ctx,
            self.ir,
            isolation_mode="pooled_shared_db",
            pii_policies=policies,
        )
        self.assertTrue(r_mask_and_rls.passed, r_mask_and_rls.repair_hint)
        self.assertIn("CONCAT('***'", r_mask_and_rls.rewritten_sql)
        self.assertIn(f"tenant_id = '{self.tid}'", r_mask_and_rls.rewritten_sql)
        self.assertIn("LIMIT 1000", r_mask_and_rls.rewritten_sql)
        self.assertEqual(len(r_mask_and_rls.rls_injected_tables), 2)

        # 5. Chasm trap detection when joining two facts via shared dimension without CTEs
        edges = [
            JoinEdge(
                edge_id="e1",
                edge_name="orders_to_customers",
                src_table="public.orders",
                dst_table="public.customers",
                join_pairs=[("customer_id", "customer_id")],
                cardinality="N:1",
                source="explicit",
                confidence=1.0,
                status="active",
                edge_weight=0.1,
            ),
            JoinEdge(
                edge_id="e2",
                edge_name="refunds_to_customers",
                src_table="public.refunds",
                dst_table="public.customers",
                join_pairs=[("customer_id", "customer_id")],
                cardinality="N:1",
                source="explicit",
                confidence=1.0,
                status="active",
                edge_weight=0.1,
            ),
        ]
        graph = WeightedJoinGraph.from_schema_and_edges(self.ir, edges)
        r_chasm = self.gatekeeper.validate_and_rewrite(
            "SELECT SUM(o.amount), SUM(r.refund_amount) FROM public.orders o JOIN public.customers c ON o.customer_id = c.customer_id JOIN public.refunds r ON r.customer_id = c.customer_id",
            self.ctx,
            self.ir,
            join_graph=graph,
        )
        self.assertFalse(r_chasm.passed)
        self.assertIn("CTE", r_chasm.repair_hint or "")

    def test_cost_dry_run_and_empty_result_diagnostics(self) -> None:
        runner = DialectCostDryRunner(max_scan_bytes=1_000_000)
        bq_blocked = runner.check(
            "SELECT * FROM public.orders",
            dialect="bigquery",
            schema_ir=self.ir,
            tables_referenced=("public.orders",),
            explain_fn=lambda sql, cmd: {"estimated_bytes": 50_000_000, "estimated_cost": 100.0},
        )
        self.assertFalse(bq_blocked.passed)
        self.assertIn("maximumBytesBilled", bq_blocked.reason)

        analyzer = EmptyResultDiagnosticAnalyzer()
        diag = analyzer.analyze(
            "SELECT * FROM public.orders WHERE status = 'complted' AND created_at >= '2027-01-01'",
            schema_ir=self.ir,
            tables_referenced=("public.orders",),
        )
        self.assertTrue(diag.has_diagnostic)
        self.assertIn("completed", diag.summary)
        self.assertIn("2026-10-01", diag.summary)


if __name__ == "__main__":
    unittest.main()
