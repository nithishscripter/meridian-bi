"""Tenant-Isolated Storage Repositories for the Self-Reinforcing Feedback Flywheel.

Provides:
  - ``FeedbackRepository`` protocol
  - ``InMemoryFeedbackStore`` (strictly partitioned by ``TenantContext.tenant_id``)
  - ``PostgresFeedbackStore`` (parameterized PostgreSQL 16 queries with mandatory
    ``SET LOCAL app.current_tenant_id`` RLS enforcement inside every transaction)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

from meridian_bi.feedback_engine.models import (
    AmbiguityPreferenceStat,
    FeedbackEvent,
    ImprovementCard,
    QueryExecutionAuditRecord,
    RejectedRelationConstraint,
)
from meridian_bi.security.isolation import TenantContext


class FeedbackRepository(Protocol):
    def append_event(self, ctx: TenantContext, event: FeedbackEvent) -> FeedbackEvent: ...
    def list_events(
        self, ctx: TenantContext, event_type: str | None = None
    ) -> list[FeedbackEvent]: ...

    def upsert_rejected_constraint(
        self, ctx: TenantContext, constraint: RejectedRelationConstraint
    ) -> RejectedRelationConstraint: ...
    def delete_rejected_constraint(
        self, ctx: TenantContext, canonical_signature: str
    ) -> bool: ...
    def list_rejected_constraints(
        self, ctx: TenantContext
    ) -> list[RejectedRelationConstraint]: ...

    def increment_ambiguity_preference(
        self,
        ctx: TenantContext,
        ambiguity_key: str,
        chosen_option_id: str,
    ) -> tuple[AmbiguityPreferenceStat, int]: ...
    def promote_ambiguity_default(
        self,
        ctx: TenantContext,
        ambiguity_key: str,
        chosen_option_id: str,
    ) -> AmbiguityPreferenceStat | None: ...
    def get_default_preferences(self, ctx: TenantContext) -> dict[str, str]: ...
    def list_ambiguity_stats(
        self, ctx: TenantContext, ambiguity_key: str | None = None
    ) -> list[AmbiguityPreferenceStat]: ...

    def save_query_audit(
        self, ctx: TenantContext, record: QueryExecutionAuditRecord
    ) -> QueryExecutionAuditRecord: ...
    def get_query_audit(
        self, ctx: TenantContext, audit_id: str
    ) -> QueryExecutionAuditRecord | None: ...
    def list_query_audits(self, ctx: TenantContext) -> list[QueryExecutionAuditRecord]: ...

    def upsert_improvement_card(
        self,
        ctx: TenantContext,
        dedupe_key: str,
        card: ImprovementCard,
    ) -> ImprovementCard: ...
    def get_improvement_card(
        self, ctx: TenantContext, card_id: str
    ) -> ImprovementCard | None: ...
    def update_improvement_card_status(
        self,
        ctx: TenantContext,
        card_id: str,
        status: str,
    ) -> ImprovementCard | None: ...
    def list_improvement_cards(
        self, ctx: TenantContext, status: str | None = "open"
    ) -> list[ImprovementCard]: ...


class _TenantFeedbackBucket:
    def __init__(self) -> None:
        self.events: list[FeedbackEvent] = []
        self.rejected: dict[str, RejectedRelationConstraint] = {}
        self.ambiguity_stats: dict[tuple[str, str], AmbiguityPreferenceStat] = {}
        self.query_audits: dict[str, QueryExecutionAuditRecord] = {}
        self.cards_by_dedupe: dict[str, ImprovementCard] = {}
        self.cards_by_id: dict[str, ImprovementCard] = {}


class InMemoryFeedbackStore:
    """Strictly tenant-isolated in-memory feedback repository."""

    def __init__(self) -> None:
        self._tenants: dict[str, _TenantFeedbackBucket] = {}

    def _bucket(self, ctx: TenantContext) -> _TenantFeedbackBucket:
        if ctx.tenant_id not in self._tenants:
            self._tenants[ctx.tenant_id] = _TenantFeedbackBucket()
        return self._tenants[ctx.tenant_id]

    def append_event(self, ctx: TenantContext, event: FeedbackEvent) -> FeedbackEvent:
        if event.tenant_id != ctx.tenant_id:
            raise ValueError("TenantContext mismatch on FeedbackEvent.")
        self._bucket(ctx).events.append(event)
        return event

    def list_events(
        self, ctx: TenantContext, event_type: str | None = None
    ) -> list[FeedbackEvent]:
        events = list(self._bucket(ctx).events)
        if event_type:
            events = [e for e in events if e.event_type.value == event_type]
        return events

    def upsert_rejected_constraint(
        self, ctx: TenantContext, constraint: RejectedRelationConstraint
    ) -> RejectedRelationConstraint:
        if constraint.tenant_id != ctx.tenant_id:
            raise ValueError("TenantContext mismatch on RejectedRelationConstraint.")
        self._bucket(ctx).rejected[constraint.canonical_signature] = constraint
        return constraint

    def delete_rejected_constraint(
        self, ctx: TenantContext, canonical_signature: str
    ) -> bool:
        return self._bucket(ctx).rejected.pop(canonical_signature, None) is not None

    def list_rejected_constraints(
        self, ctx: TenantContext
    ) -> list[RejectedRelationConstraint]:
        return list(self._bucket(ctx).rejected.values())

    def increment_ambiguity_preference(
        self,
        ctx: TenantContext,
        ambiguity_key: str,
        chosen_option_id: str,
    ) -> tuple[AmbiguityPreferenceStat, int]:
        bucket = self._bucket(ctx)
        key = (ambiguity_key, chosen_option_id)
        now = datetime.now(timezone.utc)
        existing = bucket.ambiguity_stats.get(key)
        if existing is None:
            stat = AmbiguityPreferenceStat(
                tenant_id=ctx.tenant_id,
                ambiguity_key=ambiguity_key,
                chosen_option_id=chosen_option_id,
                selection_count=1,
                last_selected_at=now,
                promoted_to_default=False,
            )
        else:
            stat = AmbiguityPreferenceStat(
                tenant_id=ctx.tenant_id,
                ambiguity_key=ambiguity_key,
                chosen_option_id=chosen_option_id,
                selection_count=existing.selection_count + 1,
                last_selected_at=now,
                promoted_to_default=existing.promoted_to_default,
            )
        bucket.ambiguity_stats[key] = stat
        total = sum(
            s.selection_count
            for (akey, _), s in bucket.ambiguity_stats.items()
            if akey == ambiguity_key
        )
        return stat, total

    def promote_ambiguity_default(
        self,
        ctx: TenantContext,
        ambiguity_key: str,
        chosen_option_id: str,
    ) -> AmbiguityPreferenceStat | None:
        bucket = self._bucket(ctx)
        key = (ambiguity_key, chosen_option_id)
        now = datetime.now(timezone.utc)
        # Clear any previous default on this ambiguity_key
        for (akey, opt), st in list(bucket.ambiguity_stats.items()):
            if akey == ambiguity_key and st.promoted_to_default and opt != chosen_option_id:
                bucket.ambiguity_stats[(akey, opt)] = AmbiguityPreferenceStat(
                    tenant_id=st.tenant_id,
                    ambiguity_key=st.ambiguity_key,
                    chosen_option_id=st.chosen_option_id,
                    selection_count=st.selection_count,
                    last_selected_at=st.last_selected_at,
                    promoted_to_default=False,
                )
        existing = bucket.ambiguity_stats.get(key)
        if existing is None:
            promoted = AmbiguityPreferenceStat(
                tenant_id=ctx.tenant_id,
                ambiguity_key=ambiguity_key,
                chosen_option_id=chosen_option_id,
                selection_count=1,
                last_selected_at=now,
                promoted_to_default=True,
            )
        else:
            promoted = AmbiguityPreferenceStat(
                tenant_id=existing.tenant_id,
                ambiguity_key=existing.ambiguity_key,
                chosen_option_id=existing.chosen_option_id,
                selection_count=existing.selection_count,
                last_selected_at=now,
                promoted_to_default=True,
            )
        bucket.ambiguity_stats[key] = promoted
        return promoted

    def get_default_preferences(self, ctx: TenantContext) -> dict[str, str]:
        bucket = self._bucket(ctx)
        return {
            st.ambiguity_key: st.chosen_option_id
            for st in bucket.ambiguity_stats.values()
            if st.promoted_to_default
        }

    def list_ambiguity_stats(
        self, ctx: TenantContext, ambiguity_key: str | None = None
    ) -> list[AmbiguityPreferenceStat]:
        stats = list(self._bucket(ctx).ambiguity_stats.values())
        if ambiguity_key:
            stats = [s for s in stats if s.ambiguity_key == ambiguity_key]
        return stats

    def save_query_audit(
        self, ctx: TenantContext, record: QueryExecutionAuditRecord
    ) -> QueryExecutionAuditRecord:
        if record.tenant_id != ctx.tenant_id:
            raise ValueError("TenantContext mismatch on QueryExecutionAuditRecord.")
        self._bucket(ctx).query_audits[record.audit_id] = record
        return record

    def get_query_audit(
        self, ctx: TenantContext, audit_id: str
    ) -> QueryExecutionAuditRecord | None:
        return self._bucket(ctx).query_audits.get(audit_id)

    def list_query_audits(self, ctx: TenantContext) -> list[QueryExecutionAuditRecord]:
        return list(self._bucket(ctx).query_audits.values())

    def upsert_improvement_card(
        self,
        ctx: TenantContext,
        dedupe_key: str,
        card: ImprovementCard,
    ) -> ImprovementCard:
        if card.tenant_id != ctx.tenant_id:
            raise ValueError("TenantContext mismatch on ImprovementCard.")
        bucket = self._bucket(ctx)
        existing = bucket.cards_by_dedupe.get(dedupe_key)
        if existing is not None:
            merged = ImprovementCard(
                card_id=existing.card_id,
                tenant_id=ctx.tenant_id,
                card_kind=card.card_kind,
                title=card.title,
                description=card.description,
                suggested_action=dict(card.suggested_action),
                occurrence_count=max(existing.occurrence_count + 1, card.occurrence_count),
                status=existing.status,
                created_at=existing.created_at,
            )
            bucket.cards_by_dedupe[dedupe_key] = merged
            bucket.cards_by_id[merged.card_id] = merged
            return merged
        bucket.cards_by_dedupe[dedupe_key] = card
        bucket.cards_by_id[card.card_id] = card
        return card

    def get_improvement_card(
        self, ctx: TenantContext, card_id: str
    ) -> ImprovementCard | None:
        return self._bucket(ctx).cards_by_id.get(card_id)

    def update_improvement_card_status(
        self,
        ctx: TenantContext,
        card_id: str,
        status: str,
    ) -> ImprovementCard | None:
        bucket = self._bucket(ctx)
        existing = bucket.cards_by_id.get(card_id)
        if existing is None:
            return None
        updated = ImprovementCard(
            card_id=existing.card_id,
            tenant_id=existing.tenant_id,
            card_kind=existing.card_kind,
            title=existing.title,
            description=existing.description,
            suggested_action=dict(existing.suggested_action),
            occurrence_count=existing.occurrence_count,
            status=status,  # type: ignore[arg-type]
            created_at=existing.created_at,
        )
        bucket.cards_by_id[card_id] = updated
        for dkey, c in list(bucket.cards_by_dedupe.items()):
            if c.card_id == card_id:
                bucket.cards_by_dedupe[dkey] = updated
        return updated

    def list_improvement_cards(
        self, ctx: TenantContext, status: str | None = "open"
    ) -> list[ImprovementCard]:
        cards = list(self._bucket(ctx).cards_by_id.values())
        if status is not None:
            cards = [c for c in cards if c.status == status]
        cards.sort(key=lambda c: (-c.occurrence_count, c.card_id))
        return cards


class PostgresFeedbackStore:
    """Parameterized PostgreSQL 16 RLS-enforced repository adapter.

    Accepts a DB-API / psycopg connection factory callable returning a context-managed
    connection. Every query runs inside a transaction with
    ``SELECT set_config('app.current_tenant_id', %s, true)`` so PostgreSQL
    ``FORCE ROW LEVEL SECURITY`` enforces tenant isolation at the database engine.
    """

    def __init__(self, conn_factory: Callable[[], Any]) -> None:
        self._conn_factory = conn_factory

    def _run_tx(self, ctx: TenantContext, fn: Callable[[Any], Any]) -> Any:
        with self._conn_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT set_config('app.current_tenant_id', %s, true);",
                    (ctx.tenant_id,),
                )
                result = fn(cur)
            conn.commit()
            return result

    def append_event(self, ctx: TenantContext, event: FeedbackEvent) -> FeedbackEvent:
        def _op(cur: Any) -> FeedbackEvent:
            cur.execute(
                """
                INSERT INTO feedback_events
                    (event_id, tenant_id, actor_id, event_type, target_kind, target_key, payload_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    event.event_id,
                    ctx.tenant_id,
                    event.actor_id,
                    event.event_type.value,
                    event.target_kind.value,
                    event.target_id,
                    json.dumps(event.payload),
                ),
            )
            return event

        return self._run_tx(ctx, _op)

    def upsert_rejected_constraint(
        self, ctx: TenantContext, constraint: RejectedRelationConstraint
    ) -> RejectedRelationConstraint:
        def _op(cur: Any) -> RejectedRelationConstraint:
            cur.execute(
                """
                INSERT INTO rejected_relation_constraints
                    (constraint_id, tenant_id, canonical_signature, src_table, dst_table,
                     join_pairs, predicate_clause, reason, rejected_by)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                ON CONFLICT (tenant_id, canonical_signature) DO UPDATE
                    SET reason = EXCLUDED.reason,
                        rejected_by = EXCLUDED.rejected_by,
                        rejected_at = NOW()
                """,
                (
                    constraint.constraint_id,
                    ctx.tenant_id,
                    constraint.canonical_signature,
                    constraint.source_table,
                    constraint.target_table,
                    json.dumps([[s, d] for s, d in constraint.join_pairs]),
                    constraint.predicate_clause,
                    constraint.reason,
                    constraint.rejected_by,
                ),
            )
            return constraint

        return self._run_tx(ctx, _op)

    def delete_rejected_constraint(
        self, ctx: TenantContext, canonical_signature: str
    ) -> bool:
        def _op(cur: Any) -> bool:
            cur.execute(
                """
                DELETE FROM rejected_relation_constraints
                WHERE tenant_id = %s AND canonical_signature = %s
                """,
                (ctx.tenant_id, canonical_signature),
            )
            return bool(cur.rowcount)

        return self._run_tx(ctx, _op)

    def list_rejected_constraints(
        self, ctx: TenantContext
    ) -> list[RejectedRelationConstraint]:
        def _op(cur: Any) -> list[RejectedRelationConstraint]:
            cur.execute(
                """
                SELECT constraint_id, tenant_id, canonical_signature, src_table, dst_table,
                       join_pairs, predicate_clause, reason, rejected_by, rejected_at
                FROM rejected_relation_constraints
                WHERE tenant_id = %s
                ORDER BY rejected_at DESC
                """,
                (ctx.tenant_id,),
            )
            rows = cur.fetchall() or []
            out: list[RejectedRelationConstraint] = []
            for r in rows:
                pairs = [(p[0], p[1]) for p in (r[5] if isinstance(r[5], list) else json.loads(r[5]))]
                out.append(
                    RejectedRelationConstraint(
                        constraint_id=str(r[0]),
                        tenant_id=str(r[1]),
                        canonical_signature=str(r[2]),
                        source_table=str(r[3]),
                        target_table=str(r[4]),
                        join_pairs=pairs,
                        predicate_clause=r[6],
                        reason=str(r[7] or ""),
                        rejected_by=str(r[8]),
                        rejected_at=r[9],
                    )
                )
            return out

        return self._run_tx(ctx, _op)


def new_id(prefix: str = "") -> str:
    """Generate a short prefixed UUID identifier."""
    uid = str(uuid.uuid4())
    return f"{prefix}_{uid[:12]}" if prefix else uid


__all__ = [
    "FeedbackRepository",
    "InMemoryFeedbackStore",
    "PostgresFeedbackStore",
    "new_id",
]
