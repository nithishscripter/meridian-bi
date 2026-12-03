"""Fully Wired End-to-End Online Query Pipeline (Hardened M-H5).

Closes every disconnected-pipeline bug from the audit:
  1. Passes active ``EmbeddingProvider`` + optional ``reranker_fn`` to
     ``FourChannelHybridRetriever.search(...)`` (vector search & Channel 4 Golden SQL live!).
  2. Feeds learned ``FeedbackEngine.ambiguity.get_default_preferences(ctx)`` into
     ``DeterministicAmbiguityGate.evaluate(...)``, records resolved user selections back
     into ``FeedbackEngine.ambiguity``, and wires ALL resolved metrics, dimensions,
     join pins, and enum filters into Steiner routing and M-Schema packing!
  3. Automatically invokes ``FiscalCalendarResolver.extract_and_resolve(...)``.
  4. Passes ``pinned_edges`` AND ``aggregated_tables`` to ``SteinerJoinGraph.resolve_join_plan``.
  5. Enforces ``HardenedSQLASTGatekeeper`` (all 6 AST checks + parameterized RLS) AND
     ``HardenedCostDryRunner`` (passing live ``explain_fn`` when available).
  6. Catches BOTH Gatekeeper violations AND live DB execution errors in a bounded surgical
     repair loop, recording failures into ``FeedbackEngine.diagnostics``.
  7. Runs ``HardenedEmptyResultAnalyzer`` on 0-row results and records recurring enum
     mismatches into ``FeedbackEngine.diagnostics``.
  8. Persists structured ``ConversationState`` (zero hardcoded schema strings!) and
     ``QueryExecutionAuditRecord`` in ``FeedbackEngine.store``.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Callable, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.context_engine.ast_gatekeeper import (
    GatekeeperResult,
    HardenedSQLASTGatekeeper,
)
from meridian_bi.context_engine.context_packer import (
    PackedPromptEnvelope,
    RetrievalScopedMSchemaPacker,
)
from meridian_bi.context_engine.execution_guard import (
    EmptyResultReport,
    HardenedCostDryRunner,
    HardenedEmptyResultAnalyzer,
)
from meridian_bi.feedback_engine import FeedbackEngine
from meridian_bi.feedback_engine.models import QueryExecutionAuditRecord
from meridian_bi.feedback_engine.store import new_id
from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph, SteinerJoinPlan
from meridian_bi.models.registry import (
    EmbeddingProvider,
    ModelCapabilityProfile,
    ModelProfileResolver,
)
from meridian_bi.relation_engine.discovery import ensure_canonical_ir
from meridian_bi.runtime.llm_gateway import LLMGateway
from meridian_bi.runtime.state_cache import ConversationStateLedger
from meridian_bi.schema_ir.models import CanonicalSchemaIR
from meridian_bi.security.isolation import TenantContext, TenantScopedCache
from meridian_bi.semantic_layer.ambiguity_gate import (
    AmbiguityDecision,
    DeterministicAmbiguityGate,
)
from meridian_bi.semantic_layer.compiler import CompiledLayer3Artifact
from meridian_bi.semantic_layer.fiscal_calendar import (
    ResolvedDateWindow,
    resolver_from_model,
)
from meridian_bi.semantic_layer.hybrid_retrieval import (
    FourChannelHybridRetriever,
    RerankerFn,
)
from meridian_bi.semantic_layer.models import ComposableMDL


class PipelineQueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    status: str  # "ok" | "needs_clarification" | "blocked" | "error"
    dialect: str
    cache_hit: bool = False
    sql: str | None = None
    bound_params: dict[str, Any] = Field(default_factory=dict)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    repair_attempts: int = 0
    ambiguity_decision: AmbiguityDecision | None = None
    fiscal_window_label: str | None = None
    join_pins_used: list[str] = Field(default_factory=list)
    empty_result_report: EmptyResultReport | None = None
    error_message: str | None = None
    prompt_tokens: int = 0


ExecuteSQLFn = Callable[[str, dict[str, Any]], list[dict[str, Any]]]


class HardenedQueryPipeline:
    """Production-hardened conversational BI pipeline wiring M-H1 through M-H5 end-to-end."""

    def __init__(
        self,
        *,
        retriever: FourChannelHybridRetriever,
        llm_gateway: LLMGateway,
        feedback_engine: FeedbackEngine | None = None,
        cache: TenantScopedCache | None = None,
        ambiguity_gate: DeterministicAmbiguityGate | None = None,
        packer: RetrievalScopedMSchemaPacker | None = None,
        gatekeeper: HardenedSQLASTGatekeeper | None = None,
        cost_runner: HardenedCostDryRunner | None = None,
        empty_analyzer: HardenedEmptyResultAnalyzer | None = None,
        max_repair_attempts: int = 2,
    ) -> None:
        self.retriever = retriever
        self.llm_gateway = llm_gateway
        self.feedback = feedback_engine or FeedbackEngine()
        self.cache = cache or TenantScopedCache()
        self.state_ledger = ConversationStateLedger(self.cache)
        self.ambiguity_gate = ambiguity_gate or DeterministicAmbiguityGate()
        self.packer = packer or RetrievalScopedMSchemaPacker()
        self.gatekeeper = gatekeeper or HardenedSQLASTGatekeeper()
        self.cost_runner = cost_runner or HardenedCostDryRunner()
        self.empty_analyzer = empty_analyzer or HardenedEmptyResultAnalyzer()
        self.max_repair_attempts = max_repair_attempts

    def run(
        self,
        ctx: TenantContext,
        *,
        question: str,
        session_id: str,
        dialect: str,
        schema_ir: CanonicalSchemaIR | Any,
        graph: SteinerJoinGraph | Any,
        mdl: ComposableMDL,
        compiled_artifact: CompiledLayer3Artifact,
        execute_fn: ExecuteSQLFn,
        embedding_provider: EmbeddingProvider | None = None,
        reranker_fn: RerankerFn | None = None,
        model_profile: ModelCapabilityProfile | None = None,
        user_selections: dict[str, str] | None = None,
        enforce_rls: bool = False,
        explain_fn: Callable[[str], Any] | None = None,
        now_utc: datetime | None = None,
        actor_id: str = "analyst",
    ) -> PipelineQueryResponse:
        ir = ensure_canonical_ir(schema_ir)
        steiner: SteinerJoinGraph = (
            graph.to_steiner_graph() if hasattr(graph, "to_steiner_graph") else graph
        )
        profile = model_profile or ModelProfileResolver().resolve("gemma-4-26b-a4b-it")
        query_id = new_id("q")

        # 1. Semantic/AST Cache Lookup (strictly tenant-scoped, includes user selections & versions)
        sel_sig = "|".join(f"{k}={v}" for k, v in sorted((user_selections or {}).items()))
        cache_key = hashlib.sha256(
            f"{question.strip().lower()}|{dialect}|{ir.schema_version}|{mdl.mdl_version}|{sel_sig}|{enforce_rls}".encode()
        ).hexdigest()[:24]
        cached = self.cache.get(ctx, "query_result", cache_key)
        if isinstance(cached, dict) and cached.get("sql"):
            return PipelineQueryResponse(
                query_id=query_id,
                status="ok",
                dialect=dialect,
                cache_hit=True,
                sql=cached["sql"],
                bound_params=cached.get("bound_params", {}),
                rows=cached.get("rows", []),
                row_count=len(cached.get("rows", [])),
                join_pins_used=cached.get("join_pins_used", []),
                fiscal_window_label=cached.get("fiscal_window_label"),
            )

        # 2. Load Multi-Turn Conversation State Ledger
        conv_state = self.state_ledger.get_or_create(ctx, session_id)

        # 3. 4-Channel Hybrid Retrieval (Vector + BM25 + pg_trgm + Golden SQL)
        retrieval = self.retriever.search(
            ctx,
            question,
            provider=embedding_provider,
            top_k=10,
            reranker_fn=reranker_fn,
        )

        # Preliminary table set for graph-level role ambiguity inspection
        prelim_tables: list[str] = []
        prelim_pins: list[str] = list(conv_state.active_join_pins)
        top_rrf = retrieval.hits[0].rrf_score if retrieval.hits else 0.0
        has_lexical_hit = any(
            h.bm25_score > 0.0 or h.synonym_boost > 0.0 for h in retrieval.hits[:6]
        )
        # Pure follow-up turn (e.g. "Now limit 1") with no new lexical match -> reuse ledger tables
        if not has_lexical_hit and conv_state.active_tables:
            prelim_tables = [t for t in conv_state.active_tables if t in ir.tables]
        else:
            relevant_hits = [
                h
                for h in retrieval.hits[:6]
                if (h.bm25_score > 0.0 or h.synonym_boost > 0.0)
                or (not has_lexical_hit and top_rrf > 0.0 and h.rrf_score >= top_rrf * 0.85)
            ]
            for hit in relevant_hits:
                for t in hit.card.tables:
                    if t in ir.tables and t not in prelim_tables:
                        prelim_tables.append(t)
                for jp in hit.card.join_pins:
                    if jp not in prelim_pins:
                        prelim_pins.append(jp)
            if not prelim_tables and conv_state.active_tables:
                prelim_tables = [t for t in conv_state.active_tables if t in ir.tables]

        prelim_plan: SteinerJoinPlan | None = None
        if len(prelim_tables) >= 2:
            prelim_plan = steiner.resolve_join_plan(
                prelim_tables, join_pins=prelim_pins
            )

        # 4. Pre-LLM Deterministic Ambiguity Gate (with learned default preferences!)
        learned_defaults = self.feedback.ambiguity.get_default_preferences(ctx)
        decision = self.ambiguity_gate.evaluate(
            question,
            retrieval,
            join_plan=prelim_plan,
            user_selections=user_selections,
            default_preferences=learned_defaults,
        )

        # Record any explicit user disambiguation choices into FeedbackEngine!
        if user_selections:
            for amb_key, chosen_opt in user_selections.items():
                amb_type = (
                    "unpinned_role_playing_join"
                    if amb_key.startswith(("role_dim:", "role_join:"))
                    else (
                        "competing_metrics"
                        if amb_key.startswith("metric")
                        else "ambiguous_entity_literal"
                    )
                )
                self.feedback.ambiguity.record_choice(
                    ctx,
                    ambiguity_type=amb_type,
                    ambiguity_key=amb_key,
                    chosen_option_id=chosen_opt,
                    chosen_join_pins=decision.resolved_join_pins,
                    actor_id=actor_id,
                )

        if decision.needs_clarification:
            return PipelineQueryResponse(
                query_id=query_id,
                status="needs_clarification",
                dialect=dialect,
                ambiguity_decision=decision,
            )

        # 5. Collect Resolved Target Tables, Aggregated Tables, & Join Pins
        resolved_pins = list(
            dict.fromkeys(list(conv_state.active_join_pins) + list(decision.resolved_join_pins))
        )
        target_tables: list[str] = []
        aggregated_tables: set[str] = set()
        default_time_col: str | None = None

        for cid in decision.resolved_metric_ids:
            mid = cid.split(":", 1)[-1]
            cm = compiled_artifact.metrics.get(mid)
            if cm and cm.status == "active":
                for t in cm.required_tables:
                    if t in ir.tables and t not in target_tables:
                        target_tables.append(t)
                ent = mdl.entities.get(cm.entity_id)
                if ent is not None:
                    aggregated_tables.add(ent.base_table)
                    if ent.default_time_column and default_time_col is None:
                        default_time_col = f"{ent.base_table}.{ent.default_time_column}" if "." not in ent.default_time_column else ent.default_time_column
                for p in cm.join_pins:
                    if p not in resolved_pins:
                        resolved_pins.append(p)

        for cid in decision.resolved_dimension_ids:
            did = cid.split(":", 1)[-1]
            cd = compiled_artifact.dimensions.get(did)
            if cd and cd.status == "active":
                for t in cd.required_tables:
                    if t in ir.tables and t not in target_tables:
                        target_tables.append(t)
                for p in cd.join_pins:
                    if p not in resolved_pins:
                        resolved_pins.append(p)

        for em in decision.resolved_enum_filters:
            if em.table_fqn in ir.tables and em.table_fqn not in target_tables:
                target_tables.append(em.table_fqn)

        for t in prelim_tables:
            if t not in target_tables:
                target_tables.append(t)
        if not target_tables and ir.tables:
            target_tables = [next(iter(ir.tables.keys()))]

        # 6. Automatic Deterministic Fiscal Calendar Resolution
        if default_time_col is None:
            for ent in mdl.entities.values():
                if ent.default_time_column:
                    default_time_col = (
                        f"{ent.base_table}.{ent.default_time_column}"
                        if "." not in ent.default_time_column
                        else ent.default_time_column
                    )
                    break
        fiscal_window: ResolvedDateWindow | None = None
        if default_time_col is not None:
            f_resolver = resolver_from_model(mdl.fiscal_calendar)
            fiscal_window = f_resolver.extract_and_resolve(
                question,
                column_expr=default_time_col,
                dialect=dialect,
                now_utc=now_utc,
            )

        # 7. Pinned Steiner Tree Join Plan with Aggregated Tables for Fan-Out Guards
        join_plan = steiner.resolve_join_plan(
            target_tables,
            join_pins=resolved_pins,
            aggregated_tables=list(aggregated_tables),
        )

        # 8. Retrieval-Scoped Adaptive M-Schema Context Packing
        state_summary = conv_state.to_compact_summary() if conv_state.turn_count > 0 else None
        packed: PackedPromptEnvelope = self.packer.pack(
            question=question,
            dialect=dialect,
            model_profile=profile,
            schema_ir=ir,
            join_plan=join_plan,
            compiled_artifact=compiled_artifact,
            retrieval=retrieval,
            ambiguity_decision=decision,
            fiscal_window=fiscal_window,
            conversation_state_summary=state_summary,
        )

        # 9. LLM Generation + 6-Check AST Gatekeeper + Cost Gate + Live Execution Surgical Repair Loop
        repair_hint: str | None = None
        last_error = ""
        final_sql: str | None = None
        final_params: dict[str, Any] = {}
        final_rows: list[dict[str, Any]] = []
        attempts_used = 0

        for attempt in range(self.max_repair_attempts + 1):
            attempts_used = attempt
            llm_resp = self.llm_gateway.generate(packed, profile, repair_hint=repair_hint)
            candidate_sql = llm_resp.output.sql

            gk: GatekeeperResult = self.gatekeeper.validate_and_rewrite(
                candidate_sql,
                dialect=dialect,
                schema_ir=ir,
                graph=steiner,
                pii_policies=mdl.pii_policies,
                tenant_id=ctx.tenant_id,
                enforce_rls=enforce_rls,
            )
            if not gk.allowed:
                err_msgs = "; ".join(f"[{v.code}] {v.message}" for v in gk.violations)
                last_error = err_msgs
                for v in gk.violations:
                    self.feedback.diagnostics.record_gatekeeper_failure(
                        ctx,
                        check_name=v.check_name,
                        failure_category=v.code.lower(),
                        identifier=v.identifier or v.code,
                        sql=candidate_sql,
                        session_id=session_id,
                        question=question,
                        actor_id=actor_id,
                    )
                repair_hint = (
                    f"Previous SQL failed AST Gatekeeper validation: {err_msgs}. "
                    f"Fix ONLY these violations using valid tables/columns/joins from M-Schema."
                )
                continue

            cost_res = self.cost_runner.check(
                gk.rewritten_sql,
                dialect=dialect,
                schema_ir=ir,
                explain_fn=explain_fn,
            )
            if not cost_res.allowed:
                last_error = cost_res.reason
                self.feedback.diagnostics.record_gatekeeper_failure(
                    ctx,
                    check_name="cost_dry_run",
                    failure_category="cost_cap_exceeded",
                    identifier="cost_dry_run",
                    sql=gk.rewritten_sql,
                    session_id=session_id,
                    question=question,
                    actor_id=actor_id,
                )
                repair_hint = (
                    f"Previous SQL failed pre-flight cost gate: {cost_res.reason}. "
                    f"Avoid CROSS JOINs and add selective filters."
                )
                continue

            # Execute against customer DB; catch runtime DB errors into the surgical repair loop!
            try:
                rows = execute_fn(gk.rewritten_sql, dict(gk.bound_params))
                final_sql = gk.rewritten_sql
                final_params = dict(gk.bound_params)
                final_rows = list(rows)
                break
            except Exception as exec_exc:
                last_error = f"DB execution error: {exec_exc}"
                self.feedback.diagnostics.record_gatekeeper_failure(
                    ctx,
                    check_name="db_execution",
                    failure_category="sql_runtime_error",
                    identifier=type(exec_exc).__name__,
                    sql=gk.rewritten_sql,
                    session_id=session_id,
                    question=question,
                    actor_id=actor_id,
                )
                repair_hint = (
                    f"Database rejected previous SQL with error: {exec_exc}. "
                    f"Fix the SQL syntax or column types for dialect={dialect}."
                )
                continue

        if final_sql is None:
            return PipelineQueryResponse(
                query_id=query_id,
                status="blocked",
                dialect=dialect,
                repair_attempts=attempts_used,
                error_message=last_error,
                prompt_tokens=packed.estimated_tokens,
            )

        # 10. Empty-Result Diagnostics & Feedback Mining on 0-row results
        empty_report: EmptyResultReport | None = None
        exec_status = "ok"
        if len(final_rows) == 0:
            exec_status = "empty_result"
            empty_report = self.empty_analyzer.analyze(final_sql, ir)
            for f in empty_report.findings:
                if f.diagnosis_kind == "enum_literal_mismatch":
                    self.feedback.diagnostics.record_empty_diagnostic(
                        ctx,
                        table_fqn=f.table_fqn,
                        column_name=f.column_name,
                        missing_literal=f.literal_value,
                        suggested_enum_value=f.suggested_value,
                        sql=final_sql,
                        session_id=session_id,
                        question=question,
                        actor_id=actor_id,
                    )

        # 11. Update Structured Conversation State Ledger & Audit Record
        conv_state.active_tables = list(join_plan.all_tables)
        conv_state.active_metrics = [m.split(":", 1)[-1] for m in decision.resolved_metric_ids]
        conv_state.active_join_pins = list(resolved_pins)
        conv_state.group_by_dimensions = [d.split(":", 1)[-1] for d in decision.resolved_dimension_ids]
        for em in decision.resolved_enum_filters:
            conv_state.active_filters[f"{em.table_fqn}.{em.column_name}"] = em.matched_value
        if fiscal_window is not None:
            conv_state.time_range = fiscal_window.label
        conv_state.last_verified_sql = final_sql
        conv_state.last_sql_ast_summary = (
            f"tables={','.join(join_plan.all_tables)}; "
            f"pins={','.join(resolved_pins)}; rows={len(final_rows)}"
        )
        conv_state.turn_count += 1
        self.state_ledger.save(ctx, conv_state)

        self.feedback.store.save_query_audit(
            ctx,
            QueryExecutionAuditRecord(
                audit_id=query_id,
                tenant_id=ctx.tenant_id,
                session_id=session_id,
                question=question,
                generated_sql=final_sql,
                execution_status=exec_status,  # type: ignore[arg-type]
                row_count=len(final_rows),
                repair_attempts=attempts_used,
            ),
        )

        # Populate tenant-scoped result cache for non-empty verified runs
        if len(final_rows) > 0:
            self.cache.set(
                ctx,
                "query_result",
                cache_key,
                {
                    "sql": final_sql,
                    "bound_params": final_params,
                    "rows": final_rows,
                    "join_pins_used": resolved_pins,
                    "fiscal_window_label": fiscal_window.label if fiscal_window else None,
                },
                ttl_seconds=300.0,
            )

        return PipelineQueryResponse(
            query_id=query_id,
            status="ok",
            dialect=dialect,
            cache_hit=False,
            sql=final_sql,
            bound_params=final_params,
            rows=final_rows,
            row_count=len(final_rows),
            repair_attempts=attempts_used,
            ambiguity_decision=decision,
            fiscal_window_label=fiscal_window.label if fiscal_window else None,
            join_pins_used=resolved_pins,
            empty_result_report=empty_report,
            prompt_tokens=packed.estimated_tokens,
        )


__all__ = [
    "ExecuteSQLFn",
    "PipelineQueryResponse",
    "HardenedQueryPipeline",
]
