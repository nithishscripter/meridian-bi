"""Canonical Schema IR and RelationshipEdge Pydantic v2 contracts (Layer 1).

Covers:
  - TypeFamily, GovernanceState, EdgeSource enums
  - JoinPair & RelationshipEdge (single, 2-3 col composite, role-playing, polymorphic)
  - EnumValueStat, ColumnStats, ColumnIR, ExplicitConstraintIR, TableIR, CanonicalSchemaIR
  - SemanticBindingRef, ImpactedSemanticRef, DriftReport, compute_table_fingerprint
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from meridian_bi._pydantic_compat import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Canonical Enums
# ---------------------------------------------------------------------------


class TypeFamily(str, Enum):
    INT = "INT"
    DECIMAL = "DECIMAL"
    STRING = "STRING"
    UUID = "UUID"
    DATE = "DATE"
    TIMESTAMP = "TIMESTAMP"
    BOOL = "BOOL"
    JSON = "JSON"
    OTHER = "OTHER"


class GovernanceState(str, Enum):
    ACTIVE = "active"
    PENDING_REVIEW = "pending_review"
    REJECTED = "rejected"
    DISABLED = "disabled"


class EdgeSource(str, Enum):
    MANUAL = "manual"
    EXPLICIT = "explicit"
    LOG_MINED = "log_mined"
    INFERRED = "inferred"
    POLYMORPHIC = "polymorphic"


# ---------------------------------------------------------------------------
# Relationship Edge Contracts
# ---------------------------------------------------------------------------


class JoinPair(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    src_col: str = Field(..., min_length=1)
    dst_col: str = Field(..., min_length=1)


class RelationshipEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edge_id: str = Field(..., min_length=1)
    edge_name: str = Field(..., min_length=1)
    source_table: str = Field(..., min_length=1)
    target_table: str = Field(..., min_length=1)
    join_pairs: list[JoinPair] = Field(..., min_length=1, max_length=3)
    cardinality: Literal["N:1", "1:1", "1:N", "N:M"] = "N:1"
    role_alias: str | None = None
    predicate_clause: str | None = None
    source: EdgeSource = EdgeSource.INFERRED
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    governance_state: GovernanceState = GovernanceState.PENDING_REVIEW
    edge_weight: float = Field(default=1.0, gt=0.0)
    evidence_breakdown: dict[str, Any] = Field(default_factory=dict)
    approved_by: str | None = None
    approved_at: datetime | None = None
    is_composite: bool = False
    is_polymorphic: bool = False

    @field_validator("join_pairs", mode="before")
    @classmethod
    def _coerce_join_pairs(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            out: list[Any] = []
            for item in value:
                if isinstance(item, JoinPair):
                    out.append(item)
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    out.append({"src_col": str(item[0]), "dst_col": str(item[1])})
                else:
                    out.append(item)
            return out
        return value

    @model_validator(mode="after")
    def _normalize_flags(self) -> RelationshipEdge:
        object.__setattr__(self, "is_composite", len(self.join_pairs) > 1)
        object.__setattr__(
            self,
            "is_polymorphic",
            bool(self.predicate_clause) or self.source == EdgeSource.POLYMORPHIC,
        )
        return self

    def canonical_signature(self) -> str:
        """Order-independent deterministic edge signature for dedup & rejection matching.

        Includes ALL sorted ``(src_col, dst_col)`` join pairs plus the normalized
        ``predicate_clause`` so composite keys with swapped column order produce the
        same signature while polymorphic edges sharing ``(entity_id -> id)`` with
        different predicates remain distinct.
        """
        pairs = "|".join(
            sorted(f"{p.src_col.lower()}={p.dst_col.lower()}" for p in self.join_pairs)
        )
        pred = re.sub(r"\s+", " ", (self.predicate_clause or "").strip()).lower()
        return f"{self.source_table.lower()}->{self.target_table.lower()}|{pairs}|{pred}"

    def to_sql_on_clause(
        self,
        src_alias: str | None = None,
        dst_alias: str | None = None,
    ) -> str:
        s_ref = src_alias or self.source_table
        d_ref = dst_alias or self.target_table
        parts = [f"{s_ref}.{p.src_col} = {d_ref}.{p.dst_col}" for p in self.join_pairs]
        if self.predicate_clause:
            pred = self.predicate_clause.strip()
            if "." not in pred.split()[0]:
                pred = f"{s_ref}.{pred}"
            parts.append(pred)
        return " AND ".join(parts)

    def join_pairs_as_tuples(self) -> list[tuple[str, str]]:
        return [(p.src_col, p.dst_col) for p in self.join_pairs]


# ---------------------------------------------------------------------------
# Layer 1 Schema IR Contracts
# ---------------------------------------------------------------------------


class EnumValueStat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str
    frequency_ratio: float | None = Field(default=None, ge=0.0, le=1.0)


class ColumnStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_count_est: int | None = Field(default=None, ge=0)
    ndv: int | None = Field(default=None, ge=0)
    null_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    min_val: Any = None
    max_val: Any = None
    avg_len: float | None = Field(default=None, ge=0.0)
    is_unique: bool | None = None
    sample_values: list[Any] = Field(default_factory=list)
    enum_values: list[EnumValueStat] = Field(default_factory=list)
    hll_sketch_b64: str | None = None
    profiled_at: datetime | None = None


class ColumnIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    raw_type: str = Field(..., min_length=1)
    type_family: TypeFamily = TypeFamily.OTHER
    nullable: bool = True
    is_pk_declared: bool = False
    is_unique_declared: bool = False
    is_indexed: bool = False
    default_expr: str | None = None
    comment: str | None = None
    is_pii_candidate: bool = False
    stats: ColumnStats = Field(default_factory=ColumnStats)


class ExplicitConstraintIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    constraint_type: Literal["PRIMARY_KEY", "UNIQUE", "FOREIGN_KEY"]
    columns: list[str] = Field(..., min_length=1)
    ref_table: str | None = None
    ref_columns: list[str] = Field(default_factory=list)


class TableIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_name: str = Field(default="public", min_length=1)
    table_name: str = Field(..., min_length=1)
    dialect: str = Field(default="postgres", min_length=1)
    table_type: Literal["BASE_TABLE", "VIEW", "MATERIALIZED_VIEW"] = "BASE_TABLE"
    row_count_est: int | None = Field(default=None, ge=0)
    comment: str | None = None
    columns: dict[str, ColumnIR] = Field(default_factory=dict)
    explicit_pks: list[list[str]] = Field(default_factory=list)
    explicit_fks: list[ExplicitConstraintIR] = Field(default_factory=list)
    inferred_pk_columns: list[str] = Field(default_factory=list)
    inferred_pk_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    table_role: Literal["fact", "dimension", "bridge", "unknown"] = "unknown"
    structural_fingerprint: str = ""

    @property
    def fq_name(self) -> str:
        return f"{self.schema_name}.{self.table_name}"

    def compute_fingerprint(self) -> str:
        fp = compute_table_fingerprint(self)
        self.structural_fingerprint = fp
        return fp


def compute_table_fingerprint(table: TableIR) -> str:
    """Deterministic SHA-256 structural fingerprint for incremental drift detection."""
    payload = {
        "fq_name": table.fq_name,
        "table_type": table.table_type,
        "columns": [
            {
                "name": col.name,
                "raw_type": col.raw_type,
                "type_family": col.type_family.value,
                "nullable": col.nullable,
                "is_pk_declared": col.is_pk_declared,
                "is_unique_declared": col.is_unique_declared,
                "comment": col.comment,
            }
            for _, col in sorted(table.columns.items())
        ],
        "explicit_pks": sorted([list(pk) for pk in table.explicit_pks]),
        "explicit_fks": sorted(
            [
                {
                    "columns": list(fk.columns),
                    "ref_table": fk.ref_table,
                    "ref_columns": list(fk.ref_columns),
                }
                for fk in table.explicit_fks
            ],
            key=lambda d: (tuple(d["columns"]), str(d["ref_table"])),
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class CanonicalSchemaIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    connection_id: str = Field(..., min_length=1)
    dialect: str = Field(default="postgres", min_length=1)
    schema_version: int = Field(default=1, ge=1)
    ingestion_mode: Literal["live_db", "ddl_only", "hybrid"] = "ddl_only"
    tables: dict[str, TableIR] = Field(default_factory=dict)
    relationships: list[RelationshipEdge] = Field(default_factory=list)
    synced_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def get_table(self, fq_name: str) -> TableIR | None:
        return self.tables.get(fq_name)

    def all_column_refs(self) -> set[str]:
        refs: set[str] = set()
        for fq_name, tbl in self.tables.items():
            for col_name in tbl.columns:
                refs.add(f"{fq_name}.{col_name}")
        return refs


# ---------------------------------------------------------------------------
# Schema Drift Impact Contracts
# ---------------------------------------------------------------------------


class SemanticBindingRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    object_kind: Literal["entity", "segment", "dimension", "metric", "golden_sql"]
    object_id: str = Field(..., min_length=1)
    column_refs: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)


class ImpactedSemanticRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    object_kind: Literal["entity", "segment", "dimension", "metric", "golden_sql"]
    object_id: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    missing_refs: list[str] = Field(default_factory=list)
    status: Literal["needs_review_drift"] = "needs_review_drift"


class DriftReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    added_tables: list[str] = Field(default_factory=list)
    dropped_tables: list[str] = Field(default_factory=list)
    modified_tables: list[str] = Field(default_factory=list)
    added_columns: list[str] = Field(default_factory=list)
    dropped_columns: list[str] = Field(default_factory=list)
    type_changed_columns: dict[str, tuple[str, str]] = Field(default_factory=dict)
    broken_join_edges: list[str] = Field(default_factory=list)
    impacted_semantics: list[ImpactedSemanticRef] = Field(default_factory=list)

    @property
    def has_drift(self) -> bool:
        return any(
            [
                self.added_tables,
                self.dropped_tables,
                self.modified_tables,
                self.added_columns,
                self.dropped_columns,
                self.type_changed_columns,
                self.broken_join_edges,
            ]
        )


__all__ = [
    "TypeFamily",
    "GovernanceState",
    "EdgeSource",
    "JoinPair",
    "RelationshipEdge",
    "EnumValueStat",
    "ColumnStats",
    "ColumnIR",
    "ExplicitConstraintIR",
    "TableIR",
    "CanonicalSchemaIR",
    "SemanticBindingRef",
    "ImpactedSemanticRef",
    "DriftReport",
    "compute_table_fingerprint",
]
