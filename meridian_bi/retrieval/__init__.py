"""Milestone 2: Dimension-Safe Hybrid Retrieval & Pre-LLM Ambiguity Gate."""

from .ambiguity_gate import (
    AmbiguityDecision,
    AmbiguityGate,
    ClarificationOption,
    ClarificationPrompt,
)
from .hybrid_index import (
    DimensionMismatchError,
    EnumGroundMatch,
    HybridSearchResult,
    RetrievalHit,
    TenantHybridRetriever,
)

__all__ = [
    "AmbiguityDecision",
    "AmbiguityGate",
    "ClarificationOption",
    "ClarificationPrompt",
    "DimensionMismatchError",
    "EnumGroundMatch",
    "HybridSearchResult",
    "RetrievalHit",
    "TenantHybridRetriever",
]
