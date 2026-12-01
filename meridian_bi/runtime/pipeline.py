"""End-to-End Online Query Pipeline (M3.5).

Orchestrates:
  Semantic Cache -> Conversation State Ledger -> Hybrid Retrieval ->
  Ambiguity Gate -> Pinned Steiner Tree -> Adaptive M-Schema Packer ->
  LLM Gateway -> 6-Check AST Gatekeeper -> Cost Dry-Run ->
  Bounded Surgical Repair Loop -> Execution + Empty-Result Diagnostics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from meridian_bi.engine.join_graph import WeightedJoinGraph
from meridian_bi.engine.schema_ir import CanonicalSchemaIR
from meridian_bi.guardrails.ast_gatekeeper import ASTGatekeeperResult, SQLASTGatekeeper
from meridian_bi.guardrails.execution_guard import (
    CostDryRunResult,
    DialectCostDryRunner,
    EmptyResultDiagnostic,
    EmptyResultDiagnosticAnalyzer,
)
from meridian_bi.models.registry import ModelCapabilityProfile
from meridian_bi.retrieval.ambiguity_gate import AmbiguityDecision, AmbiguityGate
from meridian_bi.retrieval.hybrid_index import TenantHybridRetriever
from meridian_bi.runtime.context_packer import (
    AdaptiveMSchemaPacker,
    GoldenSQLExample,
    PackedPromptContext,
)
from meridian_bi.runtime.llm_gateway import LLMGateway
from meridian_bi.runtime.state_cache import ConversationStateLedger, SemanticQueryCache
from meridian_bi.security.isolation import TenantContext, TenantScopedCache
from meridian_bi.semantics.composable_mdl import CompiledSemanticArtifact
from meridian_bi.semantics.fiscal_calendar import ResolvedDateWindow, FiscalCalendarConfig


SQLExecuteFn = Callable[[str], list[dict[str, Any]]]


@dataclass
class PipelineQueryResult:
    status: Literal["ok", "clarification_required", "blocked", "error"]
    tenant_id: str
    session_id: Optional[str]
    cache_hit: bool
    sql: Optional[str] = None
    rows: list[dict[str, Any]] = field(default_factory=list)
    clarification: Optional[AmbiguityDecision] = None
    gatekeeper: Optional[ASTGatekeeperResult] = None
    cost_dry_run: Optional[CostDryRunResult] = None
    empty_diagnostic: Optional[EmptyResultDiagnostic] = None
    repair_attempts: int = 0
    packed_prompt: Optional[PackedPromptContext] = None
    error_message: Optional[str] = None
    latency_ms: float = 0.0


class MeridianQueryPipeline:
    """Complete Online Plane pipeline for a tenant query."""

    def __init__(
        self,
        cache: Optional[TenantScopedCache] = None,
        packer: Optional[AdaptiveMSchemaPacker] = None,
        gatekeeper: Optional[SQLASTGatekeeper] = None,
        cost_runner: Optional[DialectCostDryRunner] = None,
        empty_analyzer: Optional[EmptyResultDiagnosticAnalyzer] = None,
        ambiguity_gate: Optional[AmbiguityGate] = None,
    ) -> None:
        self.cache = cache or TenantScopedCache()
        self.state_ledger = ConversationStateLedger(self.cache)
        self.semantic_cache = SemanticQueryCache(self.cache)
        self.packer = packer or AdaptiveMSchemaPacker()
        self.gatekeeper = gatekeeper or SQLASTGatekeeper()
        self.cost_runner = cost_runner or DialectCostDryRunner()
        self.empty_analyzer = empty_analyzer or EmptyResultDiagnosticAnalyzer()
        self.ambiguity_gate = ambiguity_gate or AmbiguityGate()

    def run(
        self,
        ctx: TenantContext,
        question: str,
        profile: ModelCapabilityProfile,
        schema_ir: CanonicalSchemaIR,
        join_graph: WeightedJoinGraph,
        compiled_semantics: CompiledSemanticArtifact,
        retriever: TenantHybridRetriever,
        llm_gateway: LLMGateway,
        dialect: str = "postgres",
        session_id: Optional[str] = None,
        isolation_mode: Literal["isolated_db", "pooled_shared_db"] = "isolated_db",
        rls_discriminator_col: str = "tenant_id",
        pii_policies: Optional[dict[str, str]] = None,
        fiscal_config: Optional[FiscalCalendarConfig] = None,
        fiscal_bounds: Optional[ResolvedDateWindow] = None,
        golden_examples: Optional[list[GoldenSQLExample]] = None,
        execute_sql_fn: Optional[SQLExecuteFn] = None,
        user_clarification_selections: Optional[dict[str, str]] = None,
    ) -> PipelineQueryResult:
        t0 = time.perf_counter()

        # 1. Conversation State Ledger
        state_summary = ""
        state_cache_fp = ""
        if session_id:
            state = self.state_ledger.apply_followup_utterance(ctx, session_id, question)
            state_summary = state.to_compact_summary()
            state_cache_fp = state.to_cache_fingerprint()

        # 2. Semantic Query Cache check
        cached = self.semantic_cache.get(
            ctx,
            question=question,
            dialect=dialect,
            schema_version=schema_ir.compiled_version,
            state_summary=state_cache_fp,
        )
        if cached is not None:
            return PipelineQueryResult(
                status="ok",
                tenant_id=ctx.tenant_id,
                session_id=session_id,
                cache_hit=True,
                sql=cached["sql"],
                rows=list(cached.get("rows", [])),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 3. Hybrid Retrieval
        retrieval = retriever.search(ctx, question, top_k=8)

        # 4. Pre-LLM Ambiguity Gate
        decision = self.ambiguity_gate.evaluate(
            query=question,
            retrieval=retrieval,
            user_selections=user_clarification_selections,
        )
        if decision.needs_clarification:
            return PipelineQueryResult(
                status="clarification_required",
                tenant_id=ctx.tenant_id,
                session_id=session_id,
                cache_hit=False,
                clarification=decision,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 5. Pinned Steiner Tree Join Resolution
        target_tables: list[str] = []
        pinned_edges: list[str] = []
        if session_id:
            st = self.state_ledger.get_or_create(ctx, session_id)
            target_tables.extend(st.active_tables)
            pinned_edges.extend(st.active_join_pins)
        for hit in retrieval.hits[:4]:
            for tbl in hit.card.tables:
                if tbl not in target_tables:
                    target_tables.append(tbl)
            for pin in hit.card.join_pins:
                if pin not in pinned_edges:
                    pinned_edges.append(pin)

        join_plan = (
            join_graph.resolve_join_plan(target_tables, join_pins=pinned_edges)
            if target_tables
            else None
        )

        # 6. Adaptive M-Schema Context Packing
        packed = self.packer.pack(
            question=question,
            profile=profile,
            schema_ir=schema_ir,
            dialect=dialect,
            join_plan=join_plan,
            compiled_semantics=compiled_semantics,
            retrieval=retrieval,
            fiscal_config=fiscal_config,
            fiscal_bounds=fiscal_bounds,
            conversation_state_summary=state_summary,
            golden_examples=golden_examples,
            pii_policies=pii_policies,
        )

        # 7. Bounded Surgical Repair Loop (LLM -> AST Gatekeeper -> Cost Dry-Run)
        max_attempts = 1 + max(0, profile.max_repair_retries)
        repair_hint: Optional[str] = None
        last_gate: Optional[ASTGatekeeperResult] = None
        last_cost: Optional[CostDryRunResult] = None

        for attempt in range(max_attempts):
            llm_resp = llm_gateway.generate(packed, profile, repair_hint=repair_hint)
            candidate_sql = llm_resp.output.sql

            last_gate = self.gatekeeper.validate_and_rewrite(
                sql=candidate_sql,
                ctx=ctx,
                schema_ir=schema_ir,
                dialect=dialect,
                join_graph=join_graph,
                isolation_mode=isolation_mode,
                rls_discriminator_col=rls_discriminator_col,
                pii_policies=pii_policies,
            )
            if not last_gate.passed:
                repair_hint = (
                    f"Your previous SQL was rejected by the AST Gatekeeper:\n"
                    f"SQL: {candidate_sql}\n"
                    f"Reason: {last_gate.repair_hint}\n"
                    f"Fix only this issue and return valid JSON."
                )
                continue

            last_cost = self.cost_runner.check(
                sql=last_gate.rewritten_sql,
                dialect=dialect,
                schema_ir=schema_ir,
                tables_referenced=last_gate.tables_referenced,
            )
            if not last_cost.passed:
                repair_hint = (
                    f"Your previous SQL exceeded the cost dry-run limit:\n"
                    f"SQL: {last_gate.rewritten_sql}\n"
                    f"Reason: {last_cost.reason}\n"
                    f"Add narrower filters and return valid JSON."
                )
                continue

            # Passed AST Gatekeeper + Cost Dry-Run
            rows: list[dict[str, Any]] = []
            empty_diag: Optional[EmptyResultDiagnostic] = None
            if execute_sql_fn is not None:
                rows = execute_sql_fn(last_gate.rewritten_sql)
                if len(rows) == 0:
                    empty_diag = self.empty_analyzer.analyze(
                        last_gate.rewritten_sql,
                        schema_ir=schema_ir,
                        tables_referenced=last_gate.tables_referenced,
                    )

            if session_id:
                self.state_ledger.patch(
                    ctx,
                    session_id,
                    tables=list(last_gate.tables_referenced),
                    join_pins=pinned_edges,
                    verified_sql=last_gate.rewritten_sql,
                    sql_ast_summary=f"tables={list(last_gate.tables_referenced)}",
                )

            self.semantic_cache.set(
                ctx,
                question=question,
                dialect=dialect,
                schema_version=schema_ir.compiled_version,
                payload={"sql": last_gate.rewritten_sql, "rows": rows},
                state_summary=state_cache_fp,
            )

            return PipelineQueryResult(
                status="ok",
                tenant_id=ctx.tenant_id,
                session_id=session_id,
                cache_hit=False,
                sql=last_gate.rewritten_sql,
                rows=rows,
                gatekeeper=last_gate,
                cost_dry_run=last_cost,
                empty_diagnostic=empty_diag,
                repair_attempts=attempt,
                packed_prompt=packed,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        return PipelineQueryResult(
            status="blocked",
            tenant_id=ctx.tenant_id,
            session_id=session_id,
            cache_hit=False,
            gatekeeper=last_gate,
            cost_dry_run=last_cost,
            repair_attempts=max_attempts,
            packed_prompt=packed,
            error_message=(
                (last_gate.repair_hint if last_gate and not last_gate.passed else None)
                or (last_cost.reason if last_cost and not last_cost.passed else None)
                or "SQL failed guardrail checks after maximum repair retries."
            ),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
