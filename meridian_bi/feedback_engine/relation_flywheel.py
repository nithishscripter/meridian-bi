"""Relation Approval / Rejection Flywheel (Permanent Weight & Negative-Constraint Learning).

Implements Phase 2.3 #1:
  - ``approve_edge``: promotes Pending Review edge (0.65-0.89) to ``ACTIVE``,
    ``source=EdgeSource.MANUAL``, ``confidence=1.0``, ``edge_weight=0.10``, removes
    any prior negative constraint for its canonical signature, logs ``RELATION_APPROVED``,
    and triggers optional cache invalidation / Layer 3 recompile callbacks.
  - ``reject_edge``: marks edge ``REJECTED``, upserts a persistent
    ``RejectedRelationConstraint`` keyed by ``edge.canonical_signature()`` so future
    ``RelationDiscoveryEngine.discover(...)`` re-syncs permanently suppress it, and
    logs ``RELATION_REJECTED``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from meridian_bi.feedback_engine.models import (
    FeedbackEvent,
    FeedbackEventType,
    FeedbackTargetKind,
    RejectedRelationConstraint,
)
from meridian_bi.feedback_engine.store import FeedbackRepository, new_id
from meridian_bi.schema_ir.models import EdgeSource, GovernanceState, RelationshipEdge
from meridian_bi.security.isolation import TenantContext


class RelationFlywheel:
    """Manages durable relationship approvals, rejections, and cache/recompile hooks."""

    def __init__(
        self,
        store: FeedbackRepository,
        *,
        on_graph_mutated: Callable[[TenantContext], None] | None = None,
    ) -> None:
        self.store = store
        self.on_graph_mutated = on_graph_mutated

    def approve_edge(
        self,
        ctx: TenantContext,
        edge: RelationshipEdge,
        *,
        actor_id: str = "analyst",
        role_alias: str | None = None,
    ) -> RelationshipEdge:
        """Promote an edge to ground-truth ACTIVE with weight 0.10 and confidence 1.0."""
        prev_conf = edge.confidence
        prev_weight = edge.edge_weight
        prev_state = edge.governance_state.value

        approved = RelationshipEdge(
            edge_id=edge.edge_id,
            edge_name=edge.edge_name,
            source_table=edge.source_table,
            target_table=edge.target_table,
            join_pairs=list(edge.join_pairs),
            cardinality=edge.cardinality,
            role_alias=role_alias if role_alias is not None else edge.role_alias,
            predicate_clause=edge.predicate_clause,
            source=EdgeSource.MANUAL,
            confidence=1.0,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.10,
            evidence_breakdown={
                **dict(edge.evidence_breakdown),
                "flywheel_action": "approved",
                "prev_weight": prev_weight,
                "prev_confidence": prev_conf,
            },
            approved_by=actor_id,
            approved_at=datetime.now(timezone.utc),
        )

        sig = approved.canonical_signature()
        self.store.delete_rejected_constraint(ctx, sig)
        self.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.RELATION_APPROVED,
                target_kind=FeedbackTargetKind.RELATIONSHIP_EDGE,
                target_id=approved.edge_id,
                payload={
                    "edge_name": approved.edge_name,
                    "canonical_signature": sig,
                    "prev_confidence": prev_conf,
                    "prev_weight": prev_weight,
                    "prev_state": prev_state,
                    "new_weight": 0.10,
                    "new_confidence": 1.0,
                },
            ),
        )
        if self.on_graph_mutated is not None:
            self.on_graph_mutated(ctx)
        return approved

    def reject_edge(
        self,
        ctx: TenantContext,
        edge: RelationshipEdge,
        *,
        actor_id: str = "analyst",
        reason: str = "user_rejected",
    ) -> tuple[RelationshipEdge, RejectedRelationConstraint]:
        """Mark an edge REJECTED and persist a permanent canonical negative constraint."""
        rejected_edge = RelationshipEdge(
            edge_id=edge.edge_id,
            edge_name=edge.edge_name,
            source_table=edge.source_table,
            target_table=edge.target_table,
            join_pairs=list(edge.join_pairs),
            cardinality=edge.cardinality,
            role_alias=edge.role_alias,
            predicate_clause=edge.predicate_clause,
            source=edge.source,
            confidence=edge.confidence,
            governance_state=GovernanceState.REJECTED,
            edge_weight=edge.edge_weight,
            evidence_breakdown={
                **dict(edge.evidence_breakdown),
                "flywheel_action": "rejected",
                "reason": reason,
            },
            approved_by=edge.approved_by,
            approved_at=edge.approved_at,
        )
        sig = rejected_edge.canonical_signature()
        constraint = RejectedRelationConstraint(
            constraint_id=new_id("rej"),
            tenant_id=ctx.tenant_id,
            canonical_signature=sig,
            source_table=rejected_edge.source_table,
            target_table=rejected_edge.target_table,
            join_pairs=[(p.src_col, p.dst_col) for p in rejected_edge.join_pairs],
            predicate_clause=rejected_edge.predicate_clause,
            reason=reason,
            rejected_by=actor_id,
        )
        self.store.upsert_rejected_constraint(ctx, constraint)
        self.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.RELATION_REJECTED,
                target_kind=FeedbackTargetKind.RELATIONSHIP_EDGE,
                target_id=rejected_edge.edge_id,
                payload={
                    "edge_name": rejected_edge.edge_name,
                    "canonical_signature": sig,
                    "reason": reason,
                },
            ),
        )
        if self.on_graph_mutated is not None:
            self.on_graph_mutated(ctx)
        return rejected_edge, constraint

    def load_rejected_constraints(
        self, ctx: TenantContext
    ) -> list[RejectedRelationConstraint]:
        return self.store.list_rejected_constraints(ctx)

    def load_rejected_signatures(self, ctx: TenantContext) -> set[str]:
        return {c.canonical_signature for c in self.store.list_rejected_constraints(ctx)}


__all__ = ["RelationFlywheel"]
