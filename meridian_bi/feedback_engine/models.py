"""Canonical Pydantic v2 contracts for the Self-Reinforcing Feedback Flywheel."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field


class FeedbackEventType(str, Enum):
    RELATION_APPROVED = "relation_approved"
    RELATION_REJECTED = "relation_rejected"
    RELATION_EDITED = "relation_edited"
    AMBIGUITY_RESOLVED = "ambiguity_resolved"
    CHAT_PROMOTED_TO_MDL = "chat_promoted_to_mdl"
    CHAT_PROMOTED_TO_GOLDEN = "chat_promoted_to_golden"
    SQL_REPAIR_FAILURE = "sql_repair_failure"
    EMPTY_RESULT_DIAGNOSTIC = "empty_result_diagnostic"
    DRIFT_RESOLVED = "drift_resolved"


class FeedbackTargetKind(str, Enum):
    RELATIONSHIP_EDGE = "relationship_edge"
    METRIC = "metric"
    SEGMENT = "segment"
    DIMENSION = "dimension"
    GOLDEN_SQL = "golden_sql"
    AMBIGUITY_PROMPT = "ambiguity_prompt"
    QUERY_TURN = "query_turn"


class FeedbackEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    actor_id: str = Field(..., min_length=1)
    event_type: FeedbackEventType
    target_kind: FeedbackTargetKind
    target_id: str = Field(..., min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RejectedRelationConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    constraint_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    canonical_signature: str = Field(..., min_length=1)
    source_table: str = Field(..., min_length=1)
    target_table: str = Field(..., min_length=1)
    join_pairs: list[tuple[str, str]] = Field(..., min_length=1, max_length=3)
    predicate_clause: str | None = None
    reason: str = ""
    rejected_by: str = Field(..., min_length=1)
    rejected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AmbiguityPreferenceStat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    ambiguity_key: str = Field(..., min_length=1)
    chosen_option_id: str = Field(..., min_length=1)
    selection_count: int = Field(default=1, ge=1)
    last_selected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    promoted_to_default: bool = False


class QueryExecutionAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audit_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    generated_sql: str = Field(..., min_length=1)
    execution_status: Literal["ok", "empty_result", "gatekeeper_blocked", "sql_error"]
    row_count: int = Field(default=0, ge=0)
    repair_attempts: int = Field(default=0, ge=0)
    failure_category: str | None = None
    failure_detail: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ImprovementCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    card_kind: Literal[
        "default_join_pin_suggestion",
        "enum_value_drift",
        "missing_join_edge",
        "fan_out_chasm_guard",
        "query_log_join_promotion",
        "schema_drift_repair",
    ]
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    suggested_action: dict[str, Any] = Field(default_factory=dict)
    occurrence_count: int = Field(default=1, ge=1)
    status: Literal["open", "accepted", "dismissed"] = "open"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


__all__ = [
    "FeedbackEventType",
    "FeedbackTargetKind",
    "FeedbackEvent",
    "RejectedRelationConstraint",
    "AmbiguityPreferenceStat",
    "QueryExecutionAuditRecord",
    "ImprovementCard",
]
