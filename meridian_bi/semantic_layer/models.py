"""Canonical Layer 2 Composable MDL Pydantic v2 contracts.

Enforces strict semantic binding invariants:
  - Detached string ``glossary`` is structurally forbidden (``extra="forbid"``).
  - Every ``SegmentSpec`` and ``DimensionSpec`` binds to >= 1 ``column_refs``.
  - Every ``MetricSpec`` binds either to >= 1 ``column_refs`` (base metric)
    or >= 1 ``composed_from`` metric IDs (composed metric).
  - Every ``GoldenSQLSpec`` binds to >= 1 ``tables_used`` and >= 1 ``column_refs``.
  - ``ComposableMDL.to_binding_refs()`` emits refs for all 5 object kinds
    (``entity``, ``segment``, ``dimension``, ``metric``, ``golden_sql``) so
    schema-drift impact checks never miss an entity or golden SQL query.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from zoneinfo import ZoneInfo

from meridian_bi._pydantic_compat import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from meridian_bi.schema_ir.models import SemanticBindingRef


class FiscalCalendarModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fiscal_year_start_month: int = Field(default=1, ge=1, le=12)
    week_start_day: Literal["MONDAY", "SUNDAY", "SATURDAY"] = "MONDAY"
    timezone: str = Field(default="UTC", min_length=1)

    @field_validator("timezone", mode="after")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except Exception as exc:
            raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
        return value


class PIIPolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column_ref: str = Field(..., min_length=1)
    classification: Literal["email", "phone", "ssn", "dob", "address", "financial", "custom"]
    action: Literal["deny", "mask", "allow_role"] = "mask"
    allowed_roles: list[str] = Field(default_factory=list)


class EntitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    base_table: str = Field(..., min_length=1)
    primary_key_cols: list[str] = Field(..., min_length=1)
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    default_time_column: str | None = None
    drift_status: Literal["valid", "needs_review_drift"] = "valid"


class SegmentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    filter_sql: str = Field(..., min_length=1)
    column_refs: list[str] = Field(..., min_length=1)
    join_pins: list[str] = Field(default_factory=list)
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    drift_status: Literal["valid", "needs_review_drift"] = "valid"


class DimensionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    expression_sql: str = Field(..., min_length=1)
    column_refs: list[str] = Field(..., min_length=1)
    join_pins: list[str] = Field(default_factory=list)
    data_type: Literal["string", "number", "time", "boolean"] = "string"
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    drift_status: Literal["valid", "needs_review_drift"] = "valid"


class MetricSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    expression_sql: str = Field(..., min_length=1)
    column_refs: list[str] = Field(default_factory=list)
    composed_from: list[str] = Field(default_factory=list)
    base_segments: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)
    default_time_column: str | None = None
    aggregation_kind: Literal["sum", "count", "count_distinct", "avg", "ratio", "custom"] = "custom"
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    drift_status: Literal["valid", "needs_review_drift"] = "valid"

    @model_validator(mode="after")
    def _enforce_binding(self) -> MetricSpec:
        if not self.column_refs and not self.composed_from:
            raise ValueError(
                f"Metric {self.metric_id!r} must bind to >=1 column_refs or composed_from metrics"
            )
        return self


class GoldenSQLSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    golden_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    sql: str = Field(..., min_length=1)
    dialect: str = Field(default="postgres", min_length=1)
    tables_used: list[str] = Field(..., min_length=1)
    column_refs: list[str] = Field(..., min_length=1)
    join_pins: list[str] = Field(default_factory=list)
    verified_by: str = Field(default="analyst", min_length=1)
    verified_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    drift_status: Literal["valid", "needs_review_drift"] = "valid"


class ComposableMDL(BaseModel):
    """Canonical Layer 2 semantic artifact (detached ``glossary`` structurally forbidden)."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    mdl_version: int = Field(default=1, ge=1)
    serving_mode: Literal["mdl_sqlglot", "cube_adapter"] = "mdl_sqlglot"
    fiscal_calendar: FiscalCalendarModel = Field(default_factory=FiscalCalendarModel)
    pii_policies: list[PIIPolicyModel] = Field(default_factory=list)
    entities: dict[str, EntitySpec] = Field(default_factory=dict)
    segments: dict[str, SegmentSpec] = Field(default_factory=dict)
    dimensions: dict[str, DimensionSpec] = Field(default_factory=dict)
    metrics: dict[str, MetricSpec] = Field(default_factory=dict)
    golden_sqls: dict[str, GoldenSQLSpec] = Field(default_factory=dict)

    def to_binding_refs(self) -> list[SemanticBindingRef]:
        """Emit typed Layer 1 binding references for all 5 semantic object kinds."""
        refs: list[SemanticBindingRef] = []

        for eid, ent in self.entities.items():
            col_refs = [f"{ent.base_table}.{col}" for col in ent.primary_key_cols]
            if ent.default_time_column:
                tc = (
                    ent.default_time_column
                    if "." in ent.default_time_column
                    else f"{ent.base_table}.{ent.default_time_column}"
                )
                if tc not in col_refs:
                    col_refs.append(tc)
            refs.append(
                SemanticBindingRef(
                    object_kind="entity",
                    object_id=eid,
                    column_refs=col_refs,
                    join_pins=[],
                )
            )

        for sid, seg in self.segments.items():
            refs.append(
                SemanticBindingRef(
                    object_kind="segment",
                    object_id=sid,
                    column_refs=list(seg.column_refs),
                    join_pins=list(seg.join_pins),
                )
            )

        for did, dim in self.dimensions.items():
            refs.append(
                SemanticBindingRef(
                    object_kind="dimension",
                    object_id=did,
                    column_refs=list(dim.column_refs),
                    join_pins=list(dim.join_pins),
                )
            )

        for mid, met in self.metrics.items():
            col_refs = list(met.column_refs)
            if met.default_time_column and "." in met.default_time_column:
                if met.default_time_column not in col_refs:
                    col_refs.append(met.default_time_column)
            refs.append(
                SemanticBindingRef(
                    object_kind="metric",
                    object_id=mid,
                    column_refs=col_refs,
                    join_pins=list(met.join_pins),
                )
            )

        for gid, gsql in self.golden_sqls.items():
            refs.append(
                SemanticBindingRef(
                    object_kind="golden_sql",
                    object_id=gid,
                    column_refs=list(gsql.column_refs),
                    join_pins=list(gsql.join_pins),
                )
            )

        return refs


__all__ = [
    "FiscalCalendarModel",
    "PIIPolicyModel",
    "EntitySpec",
    "SegmentSpec",
    "DimensionSpec",
    "MetricSpec",
    "GoldenSQLSpec",
    "ComposableMDL",
]
