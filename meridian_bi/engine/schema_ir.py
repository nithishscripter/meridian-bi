"""Canonical Schema Intermediate Representation (IR), SHA-256 Table Fingerprinting,
and Incremental Schema Drift Diffing with Layer 2 Semantic Impact Analysis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import re
from typing import Any, Literal, Optional

from meridian_bi.schema_ir.models import (
    EdgeSource as CanonicalEdgeSource,
    GovernanceState,
    JoinPair,
    RelationshipEdge,
)


class TypeFamily(str, Enum):
    INT = "INT"
    FLOAT = "FLOAT"
    DECIMAL = "DECIMAL"
    STRING = "STRING"
    UUID = "UUID"
    DATE = "DATE"
    TIMESTAMP = "TIMESTAMP"
    BOOL = "BOOL"
    JSON = "JSON"
    BINARY = "BINARY"
    UNKNOWN = "UNKNOWN"


TableRoleHint = Literal["fact", "dimension", "bridge", "unknown"]
SourceMode = Literal["live_db", "ddl_only"]
Cardinality = Literal["1:1", "N:1", "1:N"]
EdgeSource = Literal["manual", "explicit", "log_mined", "inferred", "polymorphic"]
GovernanceStatus = Literal["active", "pending_review", "rejected", "disabled"]


@dataclass
class EnumValueStat:
    val: str
    freq: float = 0.0


@dataclass
class ColumnStats:
    null_ratio: Optional[float] = None
    approx_ndv: Optional[int] = None
    min_val: Optional[Any] = None
    max_val: Optional[Any] = None
    avg_length: Optional[float] = None
    sample_values: list[Any] = field(default_factory=list)
    enum_values: list[EnumValueStat] = field(default_factory=list)
    pii_candidate: Optional[str] = None


@dataclass
class ColumnIR:
    name: str
    raw_type: str
    type_family: TypeFamily = TypeFamily.UNKNOWN
    nullable: bool = True
    is_explicit_pk: bool = False
    is_unique: bool = False
    is_identity: bool = False
    comment: str = ""
    check_enum_values: list[str] = field(default_factory=list)
    stats: Optional[ColumnStats] = None


@dataclass
class ExplicitConstraintIR:
    kind: Literal["primary_key", "unique", "foreign_key"]
    columns: list[str]
    ref_table: Optional[str] = None
    ref_columns: list[str] = field(default_factory=list)
    name: Optional[str] = None


@dataclass
class TableIR:
    fqn: str
    columns: list[ColumnIR] = field(default_factory=list)
    role_hint: TableRoleHint = "unknown"
    est_rows: Optional[int] = None
    comment: str = ""
    constraints: list[ExplicitConstraintIR] = field(default_factory=list)
    inferred_pk_columns: list[str] = field(default_factory=list)
    rls_column: Optional[str] = None
    last_profiled_at: Optional[str] = None

    @property
    def short_name(self) -> str:
        return self.fqn.split(".")[-1]

    def get_column(self, col_name: str) -> Optional[ColumnIR]:
        target = col_name.lower()
        for col in self.columns:
            if col.name.lower() == target:
                return col
        return None


@dataclass
class JoinEdge:
    edge_id: str
    edge_name: str
    src_table: str
    dst_table: str
    join_pairs: list[tuple[str, str]]
    cardinality: Cardinality
    source: EdgeSource
    confidence: float
    status: GovernanceStatus
    edge_weight: float
    predicate_clause: Optional[str] = None
    role_alias: Optional[str] = None
    is_composite: bool = False
    is_polymorphic: bool = False
    signals: dict[str, Optional[float]] = field(default_factory=dict)
    explanation: str = ""

    def to_sql_on_clause(
        self,
        src_alias: Optional[str] = None,
        dst_alias: Optional[str] = None,
    ) -> str:
        s_ref = src_alias or self.src_table
        d_ref = dst_alias or self.dst_table
        parts = [f"{s_ref}.{sc} = {d_ref}.{dc}" for sc, dc in self.join_pairs]
        if self.predicate_clause:
            pred = self.predicate_clause
            if src_alias and self.src_table in pred:
                pred = pred.replace(f"{self.src_table}.", f"{src_alias}.")
            elif src_alias and self.src_table.split(".")[-1] in pred:
                pred = pred.replace(f"{self.src_table.split('.')[-1]}.", f"{src_alias}.")
            parts.append(pred)
        return " AND ".join(parts)

    def canonical_signature(self) -> str:
        """Order-independent edge signature matching ``RelationshipEdge.canonical_signature()``."""
        pairs = "|".join(
            sorted(f"{sc.lower()}={dc.lower()}" for sc, dc in self.join_pairs)
        )
        pred = re.sub(r"\s+", " ", (self.predicate_clause or "").strip()).lower()
        return f"{self.src_table.lower()}->{self.dst_table.lower()}|{pairs}|{pred}"

    def to_relationship_edge(self) -> RelationshipEdge:
        """Convert legacy dataclass ``JoinEdge`` to canonical Pydantic ``RelationshipEdge``."""
        return RelationshipEdge(
            edge_id=self.edge_id,
            edge_name=self.edge_name,
            source_table=self.src_table,
            target_table=self.dst_table,
            join_pairs=[JoinPair(src_col=sc, dst_col=dc) for sc, dc in self.join_pairs],
            cardinality=self.cardinality,
            role_alias=self.role_alias,
            predicate_clause=self.predicate_clause,
            source=CanonicalEdgeSource(self.source),
            confidence=self.confidence,
            governance_state=GovernanceState(self.status),
            edge_weight=self.edge_weight,
            evidence_breakdown=dict(self.signals),
            is_composite=self.is_composite,
            is_polymorphic=self.is_polymorphic,
        )

    @classmethod
    def from_relationship_edge(cls, edge: RelationshipEdge) -> "JoinEdge":
        """Convert canonical Pydantic ``RelationshipEdge`` to legacy dataclass ``JoinEdge``."""
        card: Cardinality = "N:1" if edge.cardinality == "N:M" else edge.cardinality
        signals = {
            k: float(v) if isinstance(v, (int, float)) else None
            for k, v in edge.evidence_breakdown.items()
        }
        return cls(
            edge_id=edge.edge_id,
            edge_name=edge.edge_name,
            src_table=edge.source_table,
            dst_table=edge.target_table,
            join_pairs=edge.join_pairs_as_tuples(),
            cardinality=card,
            source=edge.source.value,
            confidence=edge.confidence,
            status=edge.governance_state.value,
            edge_weight=edge.edge_weight,
            predicate_clause=edge.predicate_clause,
            role_alias=edge.role_alias,
            is_composite=edge.is_composite,
            is_polymorphic=edge.is_polymorphic,
            signals=signals,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["join_pairs"] = [list(pair) for pair in self.join_pairs]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JoinEdge":
        copied = dict(data)
        copied["join_pairs"] = [tuple(pair) for pair in copied["join_pairs"]]
        return cls(**copied)


@dataclass
class CanonicalSchemaIR:
    tenant_id: str
    dialect: str
    source_mode: SourceMode
    tables: list[TableIR] = field(default_factory=list)
    schema_version: str = "2.2"
    compiled_version: int = 1
    captured_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def table_map(self) -> dict[str, TableIR]:
        return {t.fqn.lower(): t for t in self.tables}

    def get_table(self, fqn_or_short: str) -> Optional[TableIR]:
        key = fqn_or_short.lower()
        tmap = self.table_map()
        if key in tmap:
            return tmap[key]
        for t in self.tables:
            if t.short_name.lower() == key:
                return t
        return None

    def fingerprints(self) -> dict[str, str]:
        return {t.fqn: compute_table_fingerprint(t) for t in self.tables}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _row_count_bucket(est_rows: Optional[int]) -> str:
    if est_rows is None:
        return "unknown"
    if est_rows < 1_000:
        return "tiny"
    if est_rows < 50_000:
        return "small"
    if est_rows < 1_000_000:
        return "medium"
    if est_rows < 50_000_000:
        return "large"
    return "xlarge"


def compute_table_fingerprint(table: TableIR) -> str:
    """Deterministic SHA-256 hash over structural metadata for incremental drift sync."""
    canonical_payload = {
        "fqn": table.fqn.lower(),
        "row_bucket": _row_count_bucket(table.est_rows),
        "columns": [
            {
                "name": c.name.lower(),
                "type_family": c.type_family.value,
                "raw_type": c.raw_type.lower().strip(),
                "nullable": c.nullable,
                "is_explicit_pk": c.is_explicit_pk,
                "is_unique": c.is_unique,
            }
            for c in sorted(table.columns, key=lambda col: col.name.lower())
        ],
        "constraints": sorted(
            [
                {
                    "kind": con.kind,
                    "columns": [col.lower() for col in con.columns],
                    "ref_table": con.ref_table.lower() if con.ref_table else None,
                    "ref_columns": [col.lower() for col in con.ref_columns],
                }
                for con in table.constraints
            ],
            key=lambda x: (x["kind"], x["columns"], x["ref_table"] or ""),
        ),
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


@dataclass
class SemanticBindingRef:
    """Minimal representation of a Layer 2 semantic object for drift validation."""

    object_kind: Literal["entity", "segment", "dimension", "metric", "golden_sql"]
    object_key: str
    column_refs: list[str] = field(default_factory=list)
    join_pins: list[str] = field(default_factory=list)


@dataclass
class ImpactedSemanticRef:
    object_kind: str
    object_key: str
    drift_status: Literal["needs_review_drift"]
    broken_refs: list[str]
    suggested_renames: dict[str, str] = field(default_factory=dict)


@dataclass
class DriftReport:
    added_tables: list[str] = field(default_factory=list)
    removed_tables: list[str] = field(default_factory=list)
    modified_tables: list[str] = field(default_factory=list)
    unchanged_tables: list[str] = field(default_factory=list)
    tables_requiring_reprofile: list[str] = field(default_factory=list)
    dropped_columns: dict[str, list[str]] = field(default_factory=dict)
    added_columns: dict[str, list[str]] = field(default_factory=dict)
    suggested_column_renames: dict[str, dict[str, str]] = field(default_factory=dict)
    impacted_semantics: list[ImpactedSemanticRef] = field(default_factory=list)


def _token_jaccard(a: str, b: str) -> float:
    sa = set(a.lower().replace("-", "_").split("_"))
    sb = set(b.lower().replace("-", "_").split("_"))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class IncrementalDriftEngine:
    """Computes incremental schema diffs and Layer 2 drift impact reports."""

    def __init__(self, row_shift_threshold: float = 0.25, max_profile_age_days: int = 7):
        self.row_shift_threshold = row_shift_threshold
        self.max_profile_age_days = max_profile_age_days

    def diff(
        self,
        old_ir: Optional[CanonicalSchemaIR],
        new_ir: CanonicalSchemaIR,
        semantic_bindings: Optional[list[SemanticBindingRef]] = None,
        active_edge_names: Optional[set[str]] = None,
        now_utc: Optional[datetime] = None,
    ) -> DriftReport:
        report = DriftReport()
        now = now_utc or datetime.now(timezone.utc)

        old_tables = old_ir.table_map() if old_ir else {}
        new_tables = new_ir.table_map()

        for fqn_l, new_t in new_tables.items():
            if fqn_l not in old_tables:
                report.added_tables.append(new_t.fqn)
                report.tables_requiring_reprofile.append(new_t.fqn)
                continue

            old_t = old_tables[fqn_l]
            old_fp = compute_table_fingerprint(old_t)
            new_fp = compute_table_fingerprint(new_t)

            if old_fp != new_fp:
                report.modified_tables.append(new_t.fqn)
                report.tables_requiring_reprofile.append(new_t.fqn)
                self._diff_columns(old_t, new_t, report)
            else:
                report.unchanged_tables.append(new_t.fqn)
                if self._needs_stats_refresh(old_t, new_t, now):
                    report.tables_requiring_reprofile.append(new_t.fqn)

        for fqn_l, old_t in old_tables.items():
            if fqn_l not in new_tables:
                report.removed_tables.append(old_t.fqn)

        # Validate Layer 2 semantic bindings against new_ir + active edges
        if semantic_bindings:
            self._validate_semantic_bindings(
                new_ir=new_ir,
                semantic_bindings=semantic_bindings,
                active_edge_names=active_edge_names,
                report=report,
            )

        return report

    def _needs_stats_refresh(self, old_t: TableIR, new_t: TableIR, now: datetime) -> bool:
        if old_t.est_rows and new_t.est_rows and old_t.est_rows > 0:
            ratio = abs(new_t.est_rows - old_t.est_rows) / old_t.est_rows
            if ratio > self.row_shift_threshold:
                return True
        if old_t.last_profiled_at:
            try:
                last_dt = datetime.fromisoformat(old_t.last_profiled_at.replace("Z", "+00:00"))
                if (now - last_dt).days >= self.max_profile_age_days:
                    return True
            except ValueError:
                return True
        return False

    def _diff_columns(self, old_t: TableIR, new_t: TableIR, report: DriftReport) -> None:
        old_cols = {c.name.lower(): c for c in old_t.columns}
        new_cols = {c.name.lower(): c for c in new_t.columns}

        dropped = [old_cols[k] for k in old_cols if k not in new_cols]
        added = [new_cols[k] for k in new_cols if k not in old_cols]

        if dropped:
            report.dropped_columns[new_t.fqn] = [c.name for c in dropped]
        if added:
            report.added_columns[new_t.fqn] = [c.name for c in added]

        # Suggest likely renames based on matching type_family + lexical similarity
        renames: dict[str, str] = {}
        used_added: set[str] = set()
        for d_col in dropped:
            best_score = 0.0
            best_match: Optional[ColumnIR] = None
            for a_col in added:
                if a_col.name in used_added:
                    continue
                if a_col.type_family != d_col.type_family:
                    continue
                score = _token_jaccard(d_col.name, a_col.name)
                if score >= 0.33 and score > best_score:
                    best_score = score
                    best_match = a_col
            if best_match is not None:
                renames[d_col.name] = best_match.name
                used_added.add(best_match.name)

        if renames:
            report.suggested_column_renames[new_t.fqn] = renames

    def _validate_semantic_bindings(
        self,
        new_ir: CanonicalSchemaIR,
        semantic_bindings: list[SemanticBindingRef],
        active_edge_names: Optional[set[str]],
        report: DriftReport,
    ) -> None:
        valid_cols: set[str] = set()
        for t in new_ir.tables:
            for c in t.columns:
                valid_cols.add(f"{t.fqn.lower()}.{c.name.lower()}")
                valid_cols.add(f"{t.short_name.lower()}.{c.name.lower()}")

        for binding in semantic_bindings:
            broken: list[str] = []
            suggestions: dict[str, str] = {}

            for ref in binding.column_refs:
                norm_ref = ref.lower()
                if norm_ref not in valid_cols:
                    broken.append(f"column:{ref}")
                    parts = ref.rsplit(".", 1)
                    if len(parts) == 2:
                        tbl_part, col_part = parts
                        for tbl_fqn, rename_map in report.suggested_column_renames.items():
                            if tbl_fqn.lower() == tbl_part.lower() or tbl_fqn.lower().endswith(
                                f".{tbl_part.lower()}"
                            ):
                                if col_part in rename_map:
                                    suggestions[ref] = f"{tbl_fqn}.{rename_map[col_part]}"

            if active_edge_names is not None:
                for pin in binding.join_pins:
                    if pin not in active_edge_names:
                        broken.append(f"join_pin:{pin}")

            if broken:
                report.impacted_semantics.append(
                    ImpactedSemanticRef(
                        object_kind=binding.object_kind,
                        object_key=binding.object_key,
                        drift_status="needs_review_drift",
                        broken_refs=broken,
                        suggested_renames=suggestions,
                    )
                )
