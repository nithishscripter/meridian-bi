"""Composable 3-Layer Business Semantics Compiler, Join Pinning & Drift Safety (M2.1–M2.2).

Enforces AGENTS.md §3.2:
  - Never mutates Layer 1 (`CanonicalSchemaIR`).
  - Layer 2 defines reusable `EntitySpec`, named `SegmentSpec` filters,
    join-pinned `DimensionSpec`s, and base/recursively composed `MetricSpec`s.
  - Every Layer 2 concept binds explicitly to typed `column_refs` and/or
    `join_pins` validated against Layer 1 + `WeightedJoinGraph`.
  - Schema drift (dropped/renamed columns or broken edges) flags impacted
    objects as `needs_review_drift` and blocks silent broken SQL generation.
  - Layer 3 compilation is a pure deterministic function `compile(ir, graph, layer2)`.
  - Includes `SaveFromChatExtractor` and `NLDraftCompiler` for zero-YAML authoring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from meridian_bi.engine.join_graph import WeightedJoinGraph
from meridian_bi.engine.schema_ir import CanonicalSchemaIR, SemanticBindingRef
from meridian_bi.semantic_layer.models import (
    ComposableMDL,
    DimensionSpec as CanonicalDimensionSpec,
    EntitySpec as CanonicalEntitySpec,
    FiscalCalendarModel,
    GoldenSQLSpec,
    MetricSpec as CanonicalMetricSpec,
    PIIPolicyModel,
    SegmentSpec as CanonicalSegmentSpec,
)


SemanticStatus = Literal["active", "needs_review_drift", "disabled"]


class SemanticCycleError(ValueError):
    """Raised when composed metrics form a circular dependency graph."""


@dataclass(frozen=True)
class EntitySpec:
    entity_id: str
    name: str
    table_fqn: str
    primary_key_cols: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class SegmentSpec:
    segment_id: str
    name: str
    table_fqn: str
    filter_sql: str
    column_refs: tuple[str, ...] = ()
    join_pins: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class DimensionSpec:
    dimension_id: str
    name: str
    entity_id: str
    column_ref: str  # "schema.table.column" or "table.column"
    sql_expr: Optional[str] = None
    join_pins: tuple[str, ...] = ()
    role_group: Optional[str] = None  # e.g., "address_state" for billing_state vs shipping_state
    synonyms: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    name: str
    entity_id: str
    formula_sql: str  # Base SQL agg or composed expr referencing "{other_metric_id}"
    base_segments: tuple[str, ...] = ()
    composed_from: tuple[str, ...] = ()
    column_refs: tuple[str, ...] = ()
    join_pins: tuple[str, ...] = ()
    default_time_col: Optional[str] = None
    metric_group: Optional[str] = None  # e.g., "revenue" for gross_revenue vs net_revenue
    synonyms: tuple[str, ...] = ()
    description: str = ""


@dataclass
class Layer2SemanticSpec:
    tenant_id: str
    entities: dict[str, EntitySpec] = field(default_factory=dict)
    segments: dict[str, SegmentSpec] = field(default_factory=dict)
    dimensions: dict[str, DimensionSpec] = field(default_factory=dict)
    metrics: dict[str, MetricSpec] = field(default_factory=dict)
    golden_sqls: dict[str, GoldenSQLSpec] = field(default_factory=dict)

    def to_binding_refs(self) -> list[SemanticBindingRef]:
        """Exports typed bindings for M1 ``IncrementalDriftEngine.diff``."""
        refs: list[SemanticBindingRef] = []
        for e in self.entities.values():
            col_refs = [f"{e.table_fqn}.{col}" for col in e.primary_key_cols]
            if col_refs:
                refs.append(
                    SemanticBindingRef(
                        object_kind="entity",
                        object_key=e.entity_id,
                        column_refs=col_refs,
                        join_pins=[],
                    )
                )
        for s in self.segments.values():
            refs.append(
                SemanticBindingRef(
                    object_kind="segment",
                    object_key=s.segment_id,
                    column_refs=list(s.column_refs),
                    join_pins=list(s.join_pins),
                )
            )
        for d in self.dimensions.values():
            refs.append(
                SemanticBindingRef(
                    object_kind="dimension",
                    object_key=d.dimension_id,
                    column_refs=[d.column_ref],
                    join_pins=list(d.join_pins),
                )
            )
        for m in self.metrics.values():
            col_refs = list(m.column_refs)
            if m.default_time_col:
                col_refs.append(m.default_time_col)
            refs.append(
                SemanticBindingRef(
                    object_kind="metric",
                    object_key=m.metric_id,
                    column_refs=col_refs,
                    join_pins=list(m.join_pins),
                )
            )
        for g in self.golden_sqls.values():
            refs.append(
                SemanticBindingRef(
                    object_kind="golden_sql",
                    object_key=g.golden_id,
                    column_refs=list(g.column_refs),
                    join_pins=list(g.join_pins),
                )
            )
        return refs

    def to_composable_mdl(self) -> ComposableMDL:
        """Convert legacy Layer2SemanticSpec into strict canonical Pydantic ``ComposableMDL``."""
        ent_table_by_id = {e.entity_id: e.table_fqn for e in self.entities.values()}
        table_to_entity_id = {e.table_fqn.lower(): e.entity_id for e in self.entities.values()}

        return ComposableMDL(
            tenant_id=self.tenant_id,
            entities={
                eid: CanonicalEntitySpec(
                    entity_id=e.entity_id,
                    display_name=e.name,
                    base_table=e.table_fqn,
                    primary_key_cols=list(e.primary_key_cols) or ["id"],
                    description=e.description,
                    synonyms=list(e.synonyms),
                )
                for eid, e in self.entities.items()
            },
            segments={
                sid: CanonicalSegmentSpec(
                    segment_id=s.segment_id,
                    display_name=s.name,
                    entity_id=table_to_entity_id.get(
                        s.table_fqn.lower(), s.table_fqn.split(".")[-1]
                    ),
                    filter_sql=s.filter_sql,
                    column_refs=list(s.column_refs),
                    join_pins=list(s.join_pins),
                    description=s.description,
                    synonyms=list(s.synonyms),
                )
                for sid, s in self.segments.items()
            },
            dimensions={
                did: CanonicalDimensionSpec(
                    dimension_id=d.dimension_id,
                    display_name=d.name,
                    entity_id=d.entity_id,
                    expression_sql=d.sql_expr or d.column_ref,
                    column_refs=[d.column_ref],
                    join_pins=list(d.join_pins),
                    description=d.description,
                    synonyms=list(d.synonyms),
                )
                for did, d in self.dimensions.items()
            },
            metrics={
                mid: CanonicalMetricSpec(
                    metric_id=m.metric_id,
                    display_name=m.name,
                    entity_id=m.entity_id,
                    expression_sql=m.formula_sql,
                    column_refs=list(m.column_refs),
                    composed_from=list(m.composed_from),
                    base_segments=list(m.base_segments),
                    join_pins=list(m.join_pins),
                    default_time_column=(
                        m.default_time_col
                        if (not m.default_time_col or "." in m.default_time_col)
                        else f"{ent_table_by_id.get(m.entity_id, m.entity_id)}.{m.default_time_col}"
                    ),
                    description=m.description,
                    synonyms=list(m.synonyms),
                )
                for mid, m in self.metrics.items()
            },
            golden_sqls=dict(self.golden_sqls),
        )


@dataclass(frozen=True)
class CompiledMetric:
    metric_id: str
    name: str
    status: SemanticStatus
    expanded_formula_sql: str
    required_filters_sql: tuple[str, ...]
    required_tables: tuple[str, ...]
    column_refs: tuple[str, ...]
    join_pins: tuple[str, ...]
    composed_dependencies: tuple[str, ...]
    drift_reasons: tuple[str, ...] = ()
    metric_group: Optional[str] = None
    synonyms: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class CompiledDimension:
    dimension_id: str
    name: str
    status: SemanticStatus
    column_ref: str
    sql_expr: str
    required_tables: tuple[str, ...]
    join_pins: tuple[str, ...]
    role_group: Optional[str] = None
    drift_reasons: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class RetrievalCard:
    """Compact semantic card indexed into Layer 3 Hybrid Retrieval."""

    card_id: str
    object_type: Literal["metric", "segment", "dimension", "entity", "table"]
    name: str
    text: str
    tables: tuple[str, ...]
    join_pins: tuple[str, ...] = ()
    group_key: Optional[str] = None
    synonyms: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompiledSemanticArtifact:
    tenant_id: str
    schema_version: int
    metrics: dict[str, CompiledMetric]
    dimensions: dict[str, CompiledDimension]
    segment_statuses: dict[str, tuple[SemanticStatus, tuple[str, ...]]]
    drift_flagged_ids: tuple[str, ...]
    retrieval_cards: list[RetrievalCard]

    def active_metrics(self) -> dict[str, CompiledMetric]:
        return {k: v for k, v in self.metrics.items() if v.status == "active"}

    def active_dimensions(self) -> dict[str, CompiledDimension]:
        return {k: v for k, v in self.dimensions.items() if v.status == "active"}


_METRIC_REF_RE = re.compile(r"\{([a-zA-Z0-9_.-]+)\}")


def _split_col_ref(col_ref: str) -> tuple[str, str]:
    """Splits 'schema.table.col' or 'table.col' into (table_fqn, col_name)."""
    parts = [p.strip() for p in col_ref.split(".") if p.strip()]
    if len(parts) < 2:
        return "", col_ref.strip()
    return ".".join(parts[:-1]), parts[-1]


class SemanticCompiler:
    """Pure deterministic Layer 1 + Layer 2 -> Layer 3 compiler."""

    def compile(
        self,
        ir: CanonicalSchemaIR,
        graph: WeightedJoinGraph,
        layer2: Layer2SemanticSpec,
    ) -> CompiledSemanticArtifact:
        known_tables = {t.fqn.lower(): t for t in ir.tables}
        known_cols: dict[str, set[str]] = {
            t.fqn.lower(): {c.name.lower() for c in t.columns}
            for t in ir.tables
        }
        # Support join pins referencing edge_name, edge_id, or role_alias
        known_edges: dict[str, Any] = {}
        for edge in graph.edges:
            known_edges[edge.edge_id.lower()] = edge
            known_edges[edge.edge_name.lower()] = edge
            if edge.role_alias:
                known_edges[edge.role_alias.lower()] = edge

        def validate_refs(
            col_refs: tuple[str, ...],
            join_pins: tuple[str, ...],
        ) -> tuple[list[str], set[str]]:
            reasons: list[str] = []
            tables_used: set[str] = set()
            for ref in col_refs:
                tbl, col = _split_col_ref(ref)
                t_low = tbl.lower()
                if t_low not in known_tables:
                    reasons.append(f"missing_table:{tbl}")
                elif col.lower() not in known_cols[t_low]:
                    reasons.append(f"missing_column:{ref}")
                else:
                    tables_used.add(known_tables[t_low].fqn)
            for pin in join_pins:
                edge = known_edges.get(pin.lower())
                if edge is None:
                    reasons.append(f"missing_join_pin:{pin}")
                else:
                    tables_used.add(edge.src_table)
                    tables_used.add(edge.dst_table)
            return reasons, tables_used

        # 1. Validate Segments
        segment_statuses: dict[str, tuple[SemanticStatus, tuple[str, ...]]] = {}
        segment_tables: dict[str, set[str]] = {}
        for seg_id, seg in layer2.segments.items():
            reasons, tbls = validate_refs(seg.column_refs, seg.join_pins)
            if seg.table_fqn.lower() not in known_tables:
                reasons.append(f"missing_table:{seg.table_fqn}")
            else:
                tbls.add(known_tables[seg.table_fqn.lower()].fqn)
            status: SemanticStatus = "needs_review_drift" if reasons else "active"
            segment_statuses[seg_id] = (status, tuple(sorted(set(reasons))))
            segment_tables[seg_id] = tbls

        # 2. Validate Dimensions
        compiled_dims: dict[str, CompiledDimension] = {}
        for dim_id, dim in layer2.dimensions.items():
            reasons, tbls = validate_refs((dim.column_ref,), dim.join_pins)
            entity = layer2.entities.get(dim.entity_id)
            if entity and entity.table_fqn.lower() in known_tables:
                tbls.add(known_tables[entity.table_fqn.lower()].fqn)
            elif dim.entity_id not in layer2.entities:
                reasons.append(f"missing_entity:{dim.entity_id}")
            status = "needs_review_drift" if reasons else "active"
            compiled_dims[dim_id] = CompiledDimension(
                dimension_id=dim.dimension_id,
                name=dim.name,
                status=status,
                column_ref=dim.column_ref,
                sql_expr=dim.sql_expr or dim.column_ref,
                required_tables=tuple(sorted(tbls)),
                join_pins=dim.join_pins,
                role_group=dim.role_group,
                drift_reasons=tuple(sorted(set(reasons))),
                synonyms=dim.synonyms,
                description=dim.description,
            )

        # 3. Recursively compile Metrics with strict cycle detection
        compiled_metrics: dict[str, CompiledMetric] = {}
        visiting: list[str] = []

        def compile_metric(metric_id: str) -> CompiledMetric:
            if metric_id in compiled_metrics:
                return compiled_metrics[metric_id]
            if metric_id in visiting:
                cycle_path = " -> ".join(visiting + [metric_id])
                raise SemanticCycleError(f"Circular composed metric dependency detected: {cycle_path}")

            spec = layer2.metrics[metric_id]
            visiting.append(metric_id)
            try:
                all_col_refs = list(spec.column_refs)
                if spec.default_time_col:
                    all_col_refs.append(spec.default_time_col)
                reasons, tbls = validate_refs(tuple(all_col_refs), spec.join_pins)

                entity = layer2.entities.get(spec.entity_id)
                if entity and entity.table_fqn.lower() in known_tables:
                    tbls.add(known_tables[entity.table_fqn.lower()].fqn)
                elif spec.entity_id not in layer2.entities:
                    reasons.append(f"missing_entity:{spec.entity_id}")

                all_filters: list[str] = []
                all_pins: set[str] = set(spec.join_pins)
                all_cols: set[str] = set(all_col_refs)
                deps: set[str] = set()

                for seg_id in spec.base_segments:
                    if seg_id not in layer2.segments:
                        reasons.append(f"missing_segment:{seg_id}")
                        continue
                    seg = layer2.segments[seg_id]
                    seg_status, seg_reasons = segment_statuses[seg_id]
                    if seg_status != "active":
                        reasons.extend(f"segment({seg_id}):{r}" for r in seg_reasons)
                    all_filters.append(seg.filter_sql)
                    all_pins.update(seg.join_pins)
                    all_cols.update(seg.column_refs)
                    tbls.update(segment_tables[seg_id])

                # Discover composed dependencies from both explicit `composed_from` and `{ref}` tokens
                formula_refs = _METRIC_REF_RE.findall(spec.formula_sql)
                referenced_metrics = list(dict.fromkeys(list(spec.composed_from) + formula_refs))
                expanded_formula = spec.formula_sql

                for dep_id in referenced_metrics:
                    if dep_id not in layer2.metrics:
                        reasons.append(f"missing_composed_metric:{dep_id}")
                        continue
                    dep_compiled = compile_metric(dep_id)
                    deps.add(dep_id)
                    deps.update(dep_compiled.composed_dependencies)
                    if dep_compiled.status != "active":
                        reasons.append(f"drifted_dependency:{dep_id}")
                    expanded_formula = expanded_formula.replace(
                        f"{{{dep_id}}}",
                        f"({dep_compiled.expanded_formula_sql})",
                    )
                    all_filters.extend(dep_compiled.required_filters_sql)
                    all_pins.update(dep_compiled.join_pins)
                    all_cols.update(dep_compiled.column_refs)
                    tbls.update(dep_compiled.required_tables)

                status: SemanticStatus = "needs_review_drift" if reasons else "active"
                result = CompiledMetric(
                    metric_id=spec.metric_id,
                    name=spec.name,
                    status=status,
                    expanded_formula_sql=expanded_formula,
                    required_filters_sql=tuple(dict.fromkeys(all_filters)),
                    required_tables=tuple(sorted(tbls)),
                    column_refs=tuple(sorted(all_cols)),
                    join_pins=tuple(sorted(all_pins)),
                    composed_dependencies=tuple(sorted(deps)),
                    drift_reasons=tuple(sorted(set(reasons))),
                    metric_group=spec.metric_group,
                    synonyms=spec.synonyms,
                    description=spec.description,
                )
                compiled_metrics[metric_id] = result
                return result
            finally:
                visiting.pop()

        for m_id in layer2.metrics:
            compile_metric(m_id)

        # 4. Collect drift flags & emit Layer 3 RetrievalCards (ONLY for active objects)
        drift_flagged: list[str] = []
        cards: list[RetrievalCard] = []

        for seg_id, (st, _) in segment_statuses.items():
            if st != "active":
                drift_flagged.append(f"segment:{seg_id}")
                continue
            seg = layer2.segments[seg_id]
            cards.append(
                RetrievalCard(
                    card_id=f"segment:{seg.segment_id}",
                    object_type="segment",
                    name=seg.name,
                    text=(
                        f"Segment {seg.name} ({seg.segment_id}). "
                        f"Synonyms: {', '.join(seg.synonyms)}. "
                        f"Filter: {seg.filter_sql}. {seg.description}"
                    ),
                    tables=tuple(sorted(segment_tables[seg_id])),
                    join_pins=seg.join_pins,
                    synonyms=seg.synonyms,
                    metadata={"filter_sql": seg.filter_sql},
                )
            )

        for dim_id, dim in compiled_dims.items():
            if dim.status != "active":
                drift_flagged.append(f"dimension:{dim_id}")
                continue
            cards.append(
                RetrievalCard(
                    card_id=f"dimension:{dim.dimension_id}",
                    object_type="dimension",
                    name=dim.name,
                    text=(
                        f"Dimension {dim.name} ({dim.dimension_id}) on {dim.column_ref}. "
                        f"Synonyms: {', '.join(dim.synonyms)}. {dim.description}"
                    ),
                    tables=dim.required_tables,
                    join_pins=dim.join_pins,
                    group_key=dim.role_group,
                    synonyms=dim.synonyms,
                    metadata={"column_ref": dim.column_ref, "sql_expr": dim.sql_expr},
                )
            )

        for m_id, cm in compiled_metrics.items():
            if cm.status != "active":
                drift_flagged.append(f"metric:{m_id}")
                continue
            cards.append(
                RetrievalCard(
                    card_id=f"metric:{cm.metric_id}",
                    object_type="metric",
                    name=cm.name,
                    text=(
                        f"Metric {cm.name} ({cm.metric_id}). "
                        f"Synonyms: {', '.join(cm.synonyms)}. "
                        f"Formula: {cm.expanded_formula_sql}. "
                        f"Filters: {' AND '.join(cm.required_filters_sql)}. {cm.description}"
                    ),
                    tables=cm.required_tables,
                    join_pins=cm.join_pins,
                    group_key=cm.metric_group,
                    synonyms=cm.synonyms,
                    metadata={
                        "expanded_formula_sql": cm.expanded_formula_sql,
                        "required_filters_sql": list(cm.required_filters_sql),
                    },
                )
            )

        # Also emit Table cards from Layer 1 so ad-hoc non-metric queries still ground cleanly
        for tbl in ir.tables:
            col_summary = ", ".join(c.name for c in tbl.columns)
            cards.append(
                RetrievalCard(
                    card_id=f"table:{tbl.fqn}",
                    object_type="table",
                    name=tbl.short_name,
                    text=f"Table {tbl.fqn}. Columns: {col_summary}. {tbl.comment or ''}",
                    tables=(tbl.fqn,),
                )
            )

        return CompiledSemanticArtifact(
            tenant_id=layer2.tenant_id,
            schema_version=ir.compiled_version,
            metrics=compiled_metrics,
            dimensions=compiled_dims,
            segment_statuses=segment_statuses,
            drift_flagged_ids=tuple(sorted(drift_flagged)),
            retrieval_cards=cards,
        )


# -----------------------------------------------------------------------------
# M2.2 Zero-YAML Authoring: Save-from-Chat & NL-to-MDL Draft Compiler
# -----------------------------------------------------------------------------

_AGG_EXPR_RE = re.compile(
    r"\b((?:SUM|AVG|COUNT|MIN|MAX)\s*\([^)]+\)(?:\s*[-+*/]\s*(?:SUM|AVG|COUNT|MIN|MAX)\s*\([^)]+\))*)",
    re.IGNORECASE,
)
_WHERE_RE = re.compile(r"\bWHERE\s+(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|;|$)", re.IGNORECASE | re.DOTALL)
_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+([a-zA-Z0-9_.\"`\[\]]+)(?:\s+(?:AS\s+)?([a-zA-Z0-9_]+))?", re.IGNORECASE)
_QUALIFIED_COL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


class SaveFromChatExtractor:
    """Extracts a validated Layer 2 MetricSpec (and optional SegmentSpec) from an approved SQL query."""

    def extract_metric_from_sql(
        self,
        name: str,
        sql: str,
        ir: CanonicalSchemaIR,
        graph: WeightedJoinGraph,
        description: str = "",
        synonyms: tuple[str, ...] = (),
    ) -> tuple[MetricSpec, Optional[SegmentSpec]]:
        alias_to_fqn: dict[str, str] = {}
        referenced_tables: list[str] = []
        table_lookup = {t.fqn.lower(): t for t in ir.tables}
        short_lookup = {t.short_name.lower(): t for t in ir.tables}

        for raw_tbl, alias in _TABLE_REF_RE.findall(sql):
            clean = raw_tbl.strip('"`[]').lower()
            tbl_obj = table_lookup.get(clean) or short_lookup.get(clean.split(".")[-1])
            if not tbl_obj:
                continue
            referenced_tables.append(tbl_obj.fqn)
            alias_to_fqn[tbl_obj.short_name.lower()] = tbl_obj.fqn
            if alias and alias.upper() not in ("ON", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "GROUP", "ORDER"):
                alias_to_fqn[alias.lower()] = tbl_obj.fqn

        if not referenced_tables:
            raise ValueError("Could not resolve any known Layer 1 tables from the provided SQL.")

        col_refs: list[str] = []
        for qualifier, col in _QUALIFIED_COL_RE.findall(sql):
            fqn = alias_to_fqn.get(qualifier.lower())
            if fqn:
                tbl_obj = table_lookup[fqn.lower()]
                matched_col = tbl_obj.get_column(col)
                if matched_col is not None:
                    col_refs.append(f"{fqn}.{matched_col.name}")

        agg_match = _AGG_EXPR_RE.search(sql)
        formula = agg_match.group(1).strip() if agg_match else "COUNT(*)"
        for alias, fqn in alias_to_fqn.items():
            formula = re.sub(rf"\b{re.escape(alias)}\.", f"{fqn}.", formula)

        join_pins: list[str] = []
        unique_tables = list(dict.fromkeys(referenced_tables))
        if len(unique_tables) > 1:
            plan = graph.resolve_join_plan(unique_tables)
            join_pins = [e.edge_name for e in plan.edges]

        metric_id = _slugify(name)
        base_table = unique_tables[0]
        entity_id = _slugify(table_lookup[base_table.lower()].short_name)

        where_match = _WHERE_RE.search(sql)
        segment: Optional[SegmentSpec] = None
        base_segments: tuple[str, ...] = ()
        if where_match:
            filter_sql = " ".join(where_match.group(1).strip().split())
            for alias, fqn in alias_to_fqn.items():
                filter_sql = re.sub(rf"\b{re.escape(alias)}\.", f"{fqn}.", filter_sql)
            seg_cols = tuple(sorted(set(c for c in col_refs if c.split(".")[-1] in filter_sql)))
            seg_id = f"{metric_id}_filter"
            segment = SegmentSpec(
                segment_id=seg_id,
                name=f"{name} Filter",
                table_fqn=base_table,
                filter_sql=filter_sql,
                column_refs=seg_cols,
                description=f"Auto-extracted from approved chat query for '{name}'.",
            )
            base_segments = (seg_id,)

        metric = MetricSpec(
            metric_id=metric_id,
            name=name,
            entity_id=entity_id,
            formula_sql=formula,
            base_segments=base_segments,
            column_refs=tuple(sorted(set(col_refs))),
            join_pins=tuple(sorted(set(join_pins))),
            synonyms=synonyms,
            description=description or "Saved from verified chat SQL.",
        )
        return metric, segment


class NLDraftCompiler:
    """Zero-YAML NL-to-MDL draft helper grounding equality/comparison clauses to Layer 1 columns."""

    _CLAUSE_RE = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(=|is|equals|!=|>=|<=|>|<)\s*['\"]?([a-zA-Z0-9_.-]+)['\"]?",
        re.IGNORECASE,
    )

    def draft_segment_from_nl(
        self,
        name: str,
        nl_rule: str,
        ir: CanonicalSchemaIR,
        target_table_fqn: Optional[str] = None,
    ) -> SegmentSpec:
        target_tbl = ir.get_table(target_table_fqn) if target_table_fqn else None
        candidates = [target_tbl] if target_tbl is not None else list(ir.tables)
        matched_predicates: list[str] = []
        matched_col_refs: list[str] = []
        resolved_table: Optional[str] = target_tbl.fqn if target_tbl else None

        for raw_col, raw_op, raw_val in self._CLAUSE_RE.findall(nl_rule):
            op = "=" if raw_op.lower() in ("=", "is", "equals") else raw_op
            for tbl in candidates:
                matched_col = tbl.get_column(raw_col)
                if matched_col is not None:
                    resolved_table = resolved_table or tbl.fqn
                    matched_col_refs.append(f"{tbl.fqn}.{matched_col.name}")
                    is_num = bool(re.fullmatch(r"-?\d+(?:\.\d+)?", raw_val))
                    val_sql = raw_val if is_num else f"'{raw_val}'"
                    matched_predicates.append(f"{tbl.fqn}.{matched_col.name} {op} {val_sql}")
                    break

        if not matched_predicates or not resolved_table:
            raise ValueError(f"Unable to ground NL segment rule '{nl_rule}' to Layer 1 columns.")

        return SegmentSpec(
            segment_id=_slugify(name),
            name=name,
            table_fqn=resolved_table,
            filter_sql=" AND ".join(matched_predicates),
            column_refs=tuple(sorted(set(matched_col_refs))),
            description=f"Drafted from NL: {nl_rule}",
        )
