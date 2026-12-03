"""Self-Reinforcing Feedback Flywheel Engine (M-H4)."""

from __future__ import annotations

from typing import Callable

from meridian_bi.feedback_engine.ambiguity_learner import AmbiguityChoiceLearner
from meridian_bi.feedback_engine.chat_extractor import (
    ChatToMDLExtractor,
    ExtractedMDLPromotion,
    SQLToken,
    UnmatchedJoinCandidate,
    tokenize_sql,
)
from meridian_bi.feedback_engine.diagnostics_miner import DiagnosticsAndLogMiner
from meridian_bi.feedback_engine.models import (
    AmbiguityPreferenceStat,
    FeedbackEvent,
    FeedbackEventType,
    FeedbackTargetKind,
    ImprovementCard,
    QueryExecutionAuditRecord,
    RejectedRelationConstraint,
)
from meridian_bi.feedback_engine.relation_flywheel import RelationFlywheel
from meridian_bi.feedback_engine.store import (
    FeedbackRepository,
    InMemoryFeedbackStore,
    PostgresFeedbackStore,
    new_id,
)
from meridian_bi.security.isolation import TenantContext


class FeedbackEngine:
    """Facade wiring all four self-reinforcing flywheel subsystems over a shared tenant store."""

    def __init__(
        self,
        store: FeedbackRepository | None = None,
        *,
        on_graph_mutated: Callable[[TenantContext], None] | None = None,
    ) -> None:
        self.store: FeedbackRepository = store or InMemoryFeedbackStore()
        self.relations = RelationFlywheel(self.store, on_graph_mutated=on_graph_mutated)
        self.chat_extractor = ChatToMDLExtractor()
        self.ambiguity = AmbiguityChoiceLearner(self.store)
        self.diagnostics = DiagnosticsAndLogMiner(self.store)


__all__ = [
    "AmbiguityChoiceLearner",
    "AmbiguityPreferenceStat",
    "ChatToMDLExtractor",
    "DiagnosticsAndLogMiner",
    "ExtractedMDLPromotion",
    "FeedbackEngine",
    "FeedbackEvent",
    "FeedbackEventType",
    "FeedbackRepository",
    "FeedbackTargetKind",
    "ImprovementCard",
    "InMemoryFeedbackStore",
    "PostgresFeedbackStore",
    "QueryExecutionAuditRecord",
    "RejectedRelationConstraint",
    "RelationFlywheel",
    "SQLToken",
    "UnmatchedJoinCandidate",
    "new_id",
    "tokenize_sql",
]
