"""Milestone 1 Deterministic Core: Schema IR, Drift Diffing, DDL/Log Parser,
4-Stage PK/FK Inference Engine, and Pinned Weighted Steiner Tree Join Graph.
"""

from .schema_ir import (
    CanonicalSchemaIR,
    ColumnIR,
    ColumnStats,
    DriftReport,
    EnumValueStat,
    ExplicitConstraintIR,
    GovernanceState,
    ImpactedSemanticRef,
    IncrementalDriftEngine,
    JoinEdge,
    JoinPair,
    RelationshipEdge,
    SemanticBindingRef,
    TableIR,
    TypeFamily,
    compute_table_fingerprint,
)
from .ddl_parser import (
    MinedJoinObservation,
    MinedMetricCandidate,
    MultiDialectDDLParser,
    QueryLogJoinMiner,
    normalize_type_family,
)
from .pk_fk_engine import (
    BloomFilter,
    InferenceConfig,
    LiveSampleProvider,
    PKFKInferenceEngine,
    PKFKInferenceResult,
)
from .join_graph import (
    FanOutWarning,
    ResolvedJoinPlan,
    WeightedJoinGraph,
)
from .live_profiler import (
    DBAdapterSampleProvider,
    DialectSampleSQLBuilder,
    ProfilerBudget,
    compute_column_stats_from_rows,
    detect_pii_signal,
)
from .dialects import (
    DIALECT_PROFILES,
    DialectProfile,
    DialectRegistry,
)

__all__ = [
    "BloomFilter",
    "CanonicalSchemaIR",
    "ColumnIR",
    "ColumnStats",
    "DBAdapterSampleProvider",
    "DIALECT_PROFILES",
    "DialectProfile",
    "DialectRegistry",
    "DialectSampleSQLBuilder",
    "DriftReport",
    "EnumValueStat",
    "ExplicitConstraintIR",
    "FanOutWarning",
    "GovernanceState",
    "ImpactedSemanticRef",
    "IncrementalDriftEngine",
    "InferenceConfig",
    "JoinEdge",
    "JoinPair",
    "LiveSampleProvider",
    "MinedJoinObservation",
    "MinedMetricCandidate",
    "MultiDialectDDLParser",
    "PKFKInferenceEngine",
    "PKFKInferenceResult",
    "ProfilerBudget",
    "QueryLogJoinMiner",
    "RelationshipEdge",
    "ResolvedJoinPlan",
    "SemanticBindingRef",
    "TableIR",
    "TypeFamily",
    "WeightedJoinGraph",
    "compute_column_stats_from_rows",
    "compute_table_fingerprint",
    "detect_pii_signal",
    "normalize_type_family",
]
