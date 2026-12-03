"""Repair-Loop, Empty-Result Diagnostic & Query-Log Pattern Miner.

Implements Phase 2.3 #4:
  - Aggregates repeated SQL AST Gatekeeper failures (default >= 3 occurrences) into
    ranked, deduplicated ``ImprovementCard`` entries (``schema_drift_repair``,
    ``fan_out_chasm_guard``, ``missing_join_edge``).
  - Aggregates repeated Empty-Result literal mismatches (default >= 2 occurrences) into
    ``enum_value_drift`` ImprovementCards proposing synonym/segment fixes.
  - Promotes recurring query-log joins (default ``frequency >= 10`` and
    ``distinct_users >= 2``) into ``query_log_join_promotion`` ImprovementCards.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from meridian_bi.feedback_engine.models import (
    FeedbackEvent,
    FeedbackEventType,
    FeedbackTargetKind,
    ImprovementCard,
    QueryExecutionAuditRecord,
)
from meridian_bi.feedback_engine.store import FeedbackRepository, new_id
from meridian_bi.security.isolation import TenantContext


class DiagnosticsAndLogMiner:
    """Converts recurring runtime errors, 0-row diagnostics, and query logs into ImprovementCards."""

    def __init__(
        self,
        store: FeedbackRepository,
        *,
        gatekeeper_threshold: int = 3,
        empty_enum_threshold: int = 2,
        log_join_freq_threshold: int = 10,
        log_join_users_threshold: int = 2,
    ) -> None:
        self.store = store
        self.gatekeeper_threshold = gatekeeper_threshold
        self.empty_enum_threshold = empty_enum_threshold
        self.log_join_freq_threshold = log_join_freq_threshold
        self.log_join_users_threshold = log_join_users_threshold
        # Tenant-scoped in-memory recurrence counters (persisted alongside events in store)
        self._gk_counts: dict[tuple[str, str, str], int] = defaultdict(int)
        self._empty_counts: dict[tuple[str, str, str, str], int] = defaultdict(int)

    def record_gatekeeper_failure(
        self,
        ctx: TenantContext,
        *,
        check_name: str,
        failure_category: str,
        identifier: str,
        sql: str,
        session_id: str = "default",
        question: str = "",
        actor_id: str = "system",
    ) -> ImprovementCard | None:
        """Record an AST gatekeeper failure and emit a deduplicated ImprovementCard at threshold."""
        cat = failure_category.strip().lower()
        ident = identifier.strip()
        self.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.SQL_REPAIR_FAILURE,
                target_kind=FeedbackTargetKind.QUERY_TURN,
                target_id=f"{cat}:{ident}",
                payload={
                    "check_name": check_name,
                    "failure_category": cat,
                    "identifier": ident,
                    "sql": sql,
                    "session_id": session_id,
                },
            ),
        )
        self.store.save_query_audit(
            ctx,
            QueryExecutionAuditRecord(
                audit_id=new_id("aud"),
                tenant_id=ctx.tenant_id,
                session_id=session_id,
                question=question or f"gatekeeper:{check_name}",
                generated_sql=sql,
                execution_status="gatekeeper_blocked",
                row_count=0,
                repair_attempts=1,
                failure_category=cat,
                failure_detail=ident,
            ),
        )

        key = (ctx.tenant_id, cat, ident.lower())
        self._gk_counts[key] += 1
        count = self._gk_counts[key]
        if count < self.gatekeeper_threshold:
            return None

        if cat in ("chasm_trap", "fan_out", "multi_fact_chasm"):
            card_kind = "fan_out_chasm_guard"
            title = f"Repeated multi-fact chasm/fan-out on {ident}"
            desc = (
                f"Detected {count} blocked queries hitting chasm/fan-out on '{ident}'. "
                f"Consider enabling Cube Core symmetric aggregates or adding pre-aggregated metric definitions."
            )
            action = {"action": "enable_cube_or_preagg", "identifier": ident}
        elif cat in ("missing_join", "disconnected_tables", "unjoined_tables"):
            card_kind = "missing_join_edge"
            title = f"Add missing relationship for {ident}"
            desc = (
                f"Detected {count} queries failing due to missing join path involving '{ident}'."
            )
            action = {"action": "add_relationship", "identifier": ident}
        else:
            card_kind = "schema_drift_repair"
            title = f"Resolve recurring unknown identifier '{ident}'"
            desc = (
                f"AST Gatekeeper blocked {count} queries referencing '{ident}' ({cat}). "
                f"Run schema drift sync or update semantic bindings."
            )
            action = {"action": "resolve_schema_drift", "identifier": ident, "category": cat}

        dedupe_key = f"gk:{card_kind}:{ident.lower()}"
        card = ImprovementCard(
            card_id=new_id("card"),
            tenant_id=ctx.tenant_id,
            card_kind=card_kind,  # type: ignore[arg-type]
            title=title,
            description=desc,
            suggested_action=action,
            occurrence_count=count,
            status="open",
        )
        return self.store.upsert_improvement_card(ctx, dedupe_key, card)

    def record_empty_diagnostic(
        self,
        ctx: TenantContext,
        *,
        table_fqn: str,
        column_name: str,
        missing_literal: str,
        suggested_enum_value: str | None = None,
        sql: str = "",
        session_id: str = "default",
        question: str = "",
        actor_id: str = "system",
    ) -> ImprovementCard | None:
        """Record an empty-result enum literal mismatch and emit an ``enum_value_drift`` card."""
        tbl = table_fqn.strip()
        col = column_name.strip()
        lit = missing_literal.strip()

        self.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.EMPTY_RESULT_DIAGNOSTIC,
                target_kind=FeedbackTargetKind.QUERY_TURN,
                target_id=f"{tbl}.{col}={lit}",
                payload={
                    "table_fqn": tbl,
                    "column_name": col,
                    "missing_literal": lit,
                    "suggested_enum_value": suggested_enum_value,
                    "sql": sql,
                },
            ),
        )
        if sql:
            self.store.save_query_audit(
                ctx,
                QueryExecutionAuditRecord(
                    audit_id=new_id("aud"),
                    tenant_id=ctx.tenant_id,
                    session_id=session_id,
                    question=question or f"empty:{tbl}.{col}",
                    generated_sql=sql,
                    execution_status="empty_result",
                    row_count=0,
                    failure_category="enum_literal_mismatch",
                    failure_detail=f"{tbl}.{col}='{lit}'",
                ),
            )

        key = (ctx.tenant_id, tbl.lower(), col.lower(), lit.lower())
        self._empty_counts[key] += 1
        count = self._empty_counts[key]
        if count < self.empty_enum_threshold:
            return None

        dedupe_key = f"enum_alias:{tbl.lower()}.{col.lower()}:{lit.lower()}"
        suggestion_note = (
            f" Closest known value: '{suggested_enum_value}'."
            if suggested_enum_value
            else ""
        )
        card = ImprovementCard(
            card_id=new_id("card"),
            tenant_id=ctx.tenant_id,
            card_kind="enum_value_drift",
            title=f"Map literal '{lit}' on {tbl.split('.')[-1]}.{col}",
            description=(
                f"Queries returned 0 rows {count} times filtering {tbl}.{col} = '{lit}'.{suggestion_note} "
                f"Add an enum alias or reusable SegmentSpec."
            ),
            suggested_action={
                "action": "add_enum_alias_or_segment",
                "table_fqn": tbl,
                "column_name": col,
                "alias_literal": lit,
                "canonical_value": suggested_enum_value,
            },
            occurrence_count=count,
            status="open",
        )
        return self.store.upsert_improvement_card(ctx, dedupe_key, card)

    def ingest_query_log_candidates(
        self,
        ctx: TenantContext,
        mined_joins: Sequence[dict[str, Any]],
        *,
        existing_active_signatures: set[str] | None = None,
    ) -> list[ImprovementCard]:
        """Emit ``query_log_join_promotion`` cards for frequent unpinned log-mined joins."""
        active_sigs = existing_active_signatures or set()
        emitted: list[ImprovementCard] = []
        for item in mined_joins:
            freq = int(item.get("frequency", 0))
            users = int(item.get("distinct_users", 0))
            if freq < self.log_join_freq_threshold or users < self.log_join_users_threshold:
                continue
            src = str(item.get("source_table", ""))
            dst = str(item.get("target_table", ""))
            pairs = list(item.get("join_pairs", []))
            if not src or not dst or not pairs:
                continue
            sig = str(item.get("canonical_signature", "")).lower()
            if sig and sig in active_sigs:
                continue
            pair_txt = " AND ".join(f"{s}={d}" for s, d in pairs)
            dedupe_key = f"log_join:{sig or f'{src.lower()}:{pair_txt.lower()}:{dst.lower()}'}"
            card = ImprovementCard(
                card_id=new_id("card"),
                tenant_id=ctx.tenant_id,
                card_kind="query_log_join_promotion",
                title=f"Promote query-log join {src.split('.')[-1]} -> {dst.split('.')[-1]}",
                description=(
                    f"Observed {freq} times across {users} distinct users ({pair_txt}). "
                    f"Approve to lock into the tenant join graph at weight 0.10."
                ),
                suggested_action={
                    "action": "approve_log_join",
                    "source_table": src,
                    "target_table": dst,
                    "join_pairs": pairs,
                    "role_alias": item.get("role_alias"),
                },
                occurrence_count=freq,
                status="open",
            )
            emitted.append(self.store.upsert_improvement_card(ctx, dedupe_key, card))
        return emitted


__all__ = ["DiagnosticsAndLogMiner"]
