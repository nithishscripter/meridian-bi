"""Pure deterministic Layer 1 + Layer 2 -> Layer 3 Composable MDL Compiler & Drift Detector.

Hardening upgrades over legacy ``meridian_bi/semantics/composable_mdl.py``:
  - Operates natively on canonical Pydantic v2 ``ComposableMDL`` (zero detached ``glossary``).
  - Validates ALL 5 Layer 2 object kinds (``entity``, ``segment``, ``dimension``,
    ``metric``, ``golden_sql``) against Layer 1 columns and active ``SteinerJoinGraph`` edges.
  - Strict ``SemanticCycleError`` cycle detection on recursively composed metrics,
    transitively unioning tables, filters, ``column_refs``, and ``join_pins``.
  - Strips ``PIIPolicyModel(action="deny")`` columns from emitted Table retrieval cards.
  - Auto-infers ``role_group`` for dimensions binding the same target column via distinct
    ``join_pins``, and ``metric_group`` for competing metrics sharing an entity + synonym root.
  - Emits separate Channel 4 ``golden_sql_cards`` alongside schema/semantic ``retrieval_cards``,
    strictly blocking any ``needs_review_drift`` object from active retrieval.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.schema_ir.models import (
    CanonicalSchemaIR,
    DriftReport,
    ImpactedSemanticRef,
    RelationshipEdge,
    TableIR,
)
from meridian_bi.semantic_layer.models import ComposableMDL

if TYPE_CHECKING:
    from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph

_METRIC_REF_RE = re.compile(r"\{([a-zA-Z0-9_.-]+)\}")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class SemanticCycleError(ValueError):
    """Raised when composed Layer 2 metrics form a circular dependency graph."""


class SemanticRetrievalCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card_id: str = Field(..., min_length=1)
    object_type: Literal["entity", "segment", "dimension", "metric", "golden_sql", "table"]
    name: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    tables: list[str] = Field(default_factory=list)
    column_refs: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)
    group_key: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CompiledEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    base_table: str = Field(..., min_length=1)
    primary_key_cols: list[str] = Field(default_factory=list)
    default_time_column: str | None = None
    status: Literal["active", "needs_review_drift"] = "active"
    drift_reasons: list[str] = Field(default_factory=list)


class CompiledSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    filter_sql: str = Field(..., min_length=1)
    required_tables: list[str] = Field(default_factory=list)
    column_refs: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)
    status: Literal["active", "needs_review_drift"] = "active"
    drift_reasons: list[str] = Field(default_factory=list)


class CompiledDimension(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    expression_sql: str = Field(..., min_length=1)
    required_tables: list[str] = Field(default_factory=list)
    column_refs: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)
    role_group: str | None = None
    status: Literal["active", "needs_review_drift"] = "active"
    drift_reasons: list[str] = Field(default_factory=list)


class CompiledMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    expanded_formula_sql: str = Field(..., min_length=1)
    required_filters_sql: list[str] = Field(default_factory=list)
    required_tables: list[str] = Field(default_factory=list)
    column_refs: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)
    composed_dependencies: list[str] = Field(default_factory=list)
    metric_group: str | None = None
    status: Literal["active", "needs_review_drift"] = "active"
    drift_reasons: list[str] = Field(default_factory=list)


class CompiledGoldenSQL(BaseModel):
    model_config = ConfigDict(extra="forbid")

    golden_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    sql: str = Field(..., min_length=1)
    dialect: str = Field(default="postgres", min_length=1)
    tables_used: list[str] = Field(default_factory=list)
    column_refs: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)
    status: Literal["active", "needs_review_drift"] = "active"
    drift_reasons: list[str] = Field(default_factory=list)


class CompiledLayer3Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    schema_version: int = Field(default=1, ge=1)
    mdl_version: int = Field(default=1, ge=1)
    serving_mode: Literal["mdl_sqlglot", "cube_adapter"] = "mdl_sqlglot"
    entities: dict[str, CompiledEntity] = Field(default_factory=dict)
    segments: dict[str, CompiledSegment] = Field(default_factory=dict)
    dimensions: dict[str, CompiledDimension] = Field(default_factory=dict)
    metrics: dict[str, CompiledMetric] = Field(default_factory=dict)
    golden_sqls: dict[str, CompiledGoldenSQL] = Field(default_factory=dict)
    drift_flagged_ids: list[str] = Field(default_factory=list)
    retrieval_cards: list[SemanticRetrievalCard] = Field(default_factory=list)
    golden_sql_cards: list[SemanticRetrievalCard] = Field(default_factory=list)
    pii_denied_columns: list[str] = Field(default_factory=list)

    def active_metrics(self) -> dict[str, CompiledMetric]:
        return {k: v for k, v in self.metrics.items() if v.status == "active"}

    def active_dimensions(self) -> dict[str, CompiledDimension]:
        return {k: v for k, v in self.dimensions.items() if v.status == "active"}

    def active_golden_sqls(self) -> dict[str, CompiledGoldenSQL]:
        return {k: v for k, v in self.golden_sqls.items() if v.status == "active"}


def _split_col_ref(col_ref: str) -> tuple[str, str]:
    parts = [p.strip() for p in col_ref.split(".") if p.strip()]
    if len(parts) < 2:
        return "", col_ref.strip()
    return ".".join(parts[:-1]), parts[-1]


def _token_jaccard(a: str, b: str) -> float:
    sa = set(_TOKEN_RE.findall(a.lower()))
    sb = set(_TOKEN_RE.findall(b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class ComposableMDLCompiler:
    """Pure deterministic compiler: ``compile(layer1_ir, graph, layer2_mdl) -> layer3``."""

    def compile(
        self,
        schema_ir: CanonicalSchemaIR | Any,
        graph: SteinerJoinGraph | Any,
        mdl: ComposableMDL,
    ) -> CompiledLayer3Artifact:
        from meridian_bi.relation_engine.discovery import ensure_canonical_ir

        ir = ensure_canonical_ir(schema_ir)
        steiner = graph.to_steiner_graph() if hasattr(graph, "to_steiner_graph") else graph

        known_tables: dict[str, TableIR] = {fq.lower(): t for fq, t in ir.tables.items()}
        known_short: dict[str, TableIR] = {t.table_name.lower(): t for t in ir.tables.values()}
        known_cols: dict[str, set[str]] = {
            fq.lower(): {c.lower() for c in t.columns} for fq, t in ir.tables.items()
        }

        # Index active join edges by edge_id, edge_name, role_alias, and canonical_signature
        known_edges: dict[str, RelationshipEdge] = {}
        for edge in getattr(steiner, "edges", ()):
            known_edges[edge.edge_id.lower()] = edge
            known_edges[edge.edge_name.lower()] = edge
            known_edges[edge.canonical_signature()] = edge
            if edge.role_alias:
                known_edges[edge.role_alias.lower()] = edge

        pii_denied: set[str] = {
            p.column_ref.lower() for p in mdl.pii_policies if p.action == "deny"
        }

        def resolve_table(raw_tbl: str) -> TableIR | None:
            low = raw_tbl.lower()
            return known_tables.get(low) or known_short.get(low.split(".")[-1])

        def validate_refs(
            col_refs: Sequence[str],
            join_pins: Sequence[str],
        ) -> tuple[list[str], set[str]]:
            reasons: list[str] = []
            tables_used: set[str] = set()
            for ref in col_refs:
                tbl_part, col_part = _split_col_ref(ref)
                tbl_obj = resolve_table(tbl_part) if tbl_part else None
                if tbl_obj is None:
                    reasons.append(f"missing_table:{tbl_part or ref}")
                elif col_part.lower() not in known_cols[tbl_obj.fq_name.lower()]:
                    reasons.append(f"missing_column:{ref}")
                else:
                    tables_used.add(tbl_obj.fq_name)
            for pin in join_pins:
                edge = known_edges.get(pin.lower().strip())
                if edge is None:
                    reasons.append(f"missing_join_pin:{pin}")
                else:
                    tables_used.add(edge.source_table)
                    tables_used.add(edge.target_table)
            return reasons, tables_used

        # 1. Validate Entities
        compiled_entities: dict[str, CompiledEntity] = {}
        for eid, ent in mdl.entities.items():
            reasons: list[str] = []
            tbl_obj = resolve_table(ent.base_table)
            if tbl_obj is None:
                reasons.append(f"missing_table:{ent.base_table}")
            else:
                for pk in ent.primary_key_cols:
                    if pk.lower() not in known_cols[tbl_obj.fq_name.lower()]:
                        reasons.append(f"missing_column:{ent.base_table}.{pk}")
                if ent.default_time_column:
                    tc_tbl, tc_col = _split_col_ref(ent.default_time_column)
                    tc_target = resolve_table(tc_tbl) if tc_tbl else tbl_obj
                    if tc_target is None or tc_col.lower() not in known_cols[tc_target.fq_name.lower()]:
                        reasons.append(f"missing_column:{ent.default_time_column}")
            status: Literal["active", "needs_review_drift"] = (
                "needs_review_drift" if reasons else "active"
            )
            compiled_entities[eid] = CompiledEntity(
                entity_id=ent.entity_id,
                display_name=ent.display_name,
                base_table=tbl_obj.fq_name if tbl_obj else ent.base_table,
                primary_key_cols=list(ent.primary_key_cols),
                default_time_column=ent.default_time_column,
                status=status,
                drift_reasons=sorted(set(reasons)),
            )

        # 2. Validate Segments
        compiled_segments: dict[str, CompiledSegment] = {}
        for sid, seg in mdl.segments.items():
            reasons, tbls = validate_refs(seg.column_refs, seg.join_pins)
            ent = compiled_entities.get(seg.entity_id)
            if ent is None:
                reasons.append(f"missing_entity:{seg.entity_id}")
            elif ent.status != "active":
                reasons.append(f"drifted_entity:{seg.entity_id}")
            else:
                tbls.add(ent.base_table)
            status = "needs_review_drift" if reasons else "active"
            compiled_segments[sid] = CompiledSegment(
                segment_id=seg.segment_id,
                display_name=seg.display_name,
                entity_id=seg.entity_id,
                filter_sql=seg.filter_sql,
                required_tables=sorted(tbls),
                column_refs=sorted(set(seg.column_refs)),
                join_pins=list(seg.join_pins),
                status=status,
                drift_reasons=sorted(set(reasons)),
            )

        # 3. Validate Dimensions + Auto-infer role_group for sibling role-pinned dimensions
        col_signature_to_dims: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        for did, dim in mdl.dimensions.items():
            sig = (dim.entity_id, tuple(sorted(c.lower() for c in dim.column_refs)))
            col_signature_to_dims.setdefault(sig, []).append(did)

        inferred_role_groups: dict[str, str] = {}
        for (eid, col_sig), dim_ids in col_signature_to_dims.items():
            if len(dim_ids) >= 2:
                distinct_pin_sets = {tuple(sorted(mdl.dimensions[d].join_pins)) for d in dim_ids}
                if len(distinct_pin_sets) >= 2:
                    group_label = col_sig[0].split(".")[-1] if col_sig else eid
                    for d in dim_ids:
                        inferred_role_groups[d] = f"{eid}:{group_label}"

        compiled_dims: dict[str, CompiledDimension] = {}
        for did, dim in mdl.dimensions.items():
            reasons, tbls = validate_refs(dim.column_refs, dim.join_pins)
            ent = compiled_entities.get(dim.entity_id)
            if ent is None:
                reasons.append(f"missing_entity:{dim.entity_id}")
            elif ent.status != "active":
                reasons.append(f"drifted_entity:{dim.entity_id}")
            else:
                tbls.add(ent.base_table)
            status = "needs_review_drift" if reasons else "active"
            compiled_dims[did] = CompiledDimension(
                dimension_id=dim.dimension_id,
                display_name=dim.display_name,
                entity_id=dim.entity_id,
                expression_sql=dim.expression_sql,
                required_tables=sorted(tbls),
                column_refs=sorted(set(dim.column_refs)),
                join_pins=list(dim.join_pins),
                role_group=inferred_role_groups.get(did),
                status=status,
                drift_reasons=sorted(set(reasons)),
            )

        # 4. Recursively Compile Metrics with Strict Cycle Detection & Metric Group Inference
        metric_groups = self._infer_metric_groups(mdl)
        compiled_metrics: dict[str, CompiledMetric] = {}
        visiting: list[str] = []

        def compile_metric(mid: str) -> CompiledMetric:
            if mid in compiled_metrics:
                return compiled_metrics[mid]
            if mid in visiting:
                cycle = " -> ".join(visiting + [mid])
                raise SemanticCycleError(f"Circular composed metric dependency detected: {cycle}")

            spec = mdl.metrics[mid]
            visiting.append(mid)
            try:
                all_col_refs = list(spec.column_refs)
                if spec.default_time_column and "." in spec.default_time_column:
                    all_col_refs.append(spec.default_time_column)
                reasons, tbls = validate_refs(all_col_refs, spec.join_pins)

                ent = compiled_entities.get(spec.entity_id)
                if ent is None:
                    reasons.append(f"missing_entity:{spec.entity_id}")
                elif ent.status != "active":
                    reasons.append(f"drifted_entity:{spec.entity_id}")
                else:
                    tbls.add(ent.base_table)

                all_filters: list[str] = []
                all_pins: set[str] = set(spec.join_pins)
                all_cols: set[str] = set(all_col_refs)
                deps: set[str] = set()

                for sid in spec.base_segments:
                    cseg = compiled_segments.get(sid)
                    if cseg is None:
                        reasons.append(f"missing_segment:{sid}")
                        continue
                    if cseg.status != "active":
                        reasons.extend(f"segment({sid}):{r}" for r in cseg.drift_reasons)
                    all_filters.append(cseg.filter_sql)
                    all_pins.update(cseg.join_pins)
                    all_cols.update(cseg.column_refs)
                    tbls.update(cseg.required_tables)

                formula_refs = _METRIC_REF_RE.findall(spec.expression_sql)
                referenced = list(dict.fromkeys(list(spec.composed_from) + formula_refs))
                expanded_formula = spec.expression_sql

                for dep_id in referenced:
                    if dep_id not in mdl.metrics:
                        reasons.append(f"missing_composed_metric:{dep_id}")
                        continue
                    dep_cm = compile_metric(dep_id)
                    deps.add(dep_id)
                    deps.update(dep_cm.composed_dependencies)
                    if dep_cm.status != "active":
                        reasons.append(f"drifted_dependency:{dep_id}")
                    expanded_formula = expanded_formula.replace(
                        f"{{{dep_id}}}",
                        f"({dep_cm.expanded_formula_sql})",
                    )
                    all_filters.extend(dep_cm.required_filters_sql)
                    all_pins.update(dep_cm.join_pins)
                    all_cols.update(dep_cm.column_refs)
                    tbls.update(dep_cm.required_tables)

                m_status: Literal["active", "needs_review_drift"] = (
                    "needs_review_drift" if reasons else "active"
                )
                cm = CompiledMetric(
                    metric_id=spec.metric_id,
                    display_name=spec.display_name,
                    entity_id=spec.entity_id,
                    expanded_formula_sql=expanded_formula,
                    required_filters_sql=list(dict.fromkeys(all_filters)),
                    required_tables=sorted(tbls),
                    column_refs=sorted(all_cols),
                    join_pins=sorted(all_pins),
                    composed_dependencies=sorted(deps),
                    metric_group=metric_groups.get(mid),
                    status=m_status,
                    drift_reasons=sorted(set(reasons)),
                )
                compiled_metrics[mid] = cm
                return cm
            finally:
                visiting.pop()

        for mid in mdl.metrics:
            compile_metric(mid)

        # 5. Validate Golden SQL Specs
        compiled_goldens: dict[str, CompiledGoldenSQL] = {}
        for gid, gsql in mdl.golden_sqls.items():
            reasons, tbls = validate_refs(gsql.column_refs, gsql.join_pins)
            for raw_t in gsql.tables_used:
                tbl_obj = resolve_table(raw_t)
                if tbl_obj is None:
                    reasons.append(f"missing_table:{raw_t}")
                else:
                    tbls.add(tbl_obj.fq_name)
            g_status: Literal["active", "needs_review_drift"] = (
                "needs_review_drift" if reasons else "active"
            )
            compiled_goldens[gid] = CompiledGoldenSQL(
                golden_id=gsql.golden_id,
                question=gsql.question,
                sql=gsql.sql,
                dialect=gsql.dialect,
                tables_used=sorted(tbls),
                column_refs=sorted(set(gsql.column_refs)),
                join_pins=list(gsql.join_pins),
                status=g_status,
                drift_reasons=sorted(set(reasons)),
            )

        # 6. Collect Drift Flags & Build Structured Retrieval Cards (ONLY active objects; PII deny stripped)
        drift_flagged: list[str] = []
        cards: list[SemanticRetrievalCard] = []
        golden_cards: list[SemanticRetrievalCard] = []

        for eid, ce in compiled_entities.items():
            if ce.status != "active":
                drift_flagged.append(f"entity:{eid}")
                continue
            spec = mdl.entities[eid]
            cards.append(
                SemanticRetrievalCard(
                    card_id=f"entity:{eid}",
                    object_type="entity",
                    name=ce.display_name,
                    text=(
                        f"Entity {ce.display_name} ({eid}) on {ce.base_table}. "
                        f"Synonyms: {', '.join(spec.synonyms)}. {spec.description}"
                    ).strip(),
                    tables=[ce.base_table],
                    column_refs=[f"{ce.base_table}.{c}" for c in ce.primary_key_cols],
                    synonyms=list(spec.synonyms),
                )
            )

        for sid, cs in compiled_segments.items():
            if cs.status != "active":
                drift_flagged.append(f"segment:{sid}")
                continue
            spec = mdl.segments[sid]
            cards.append(
                SemanticRetrievalCard(
                    card_id=f"segment:{sid}",
                    object_type="segment",
                    name=cs.display_name,
                    text=(
                        f"Segment {cs.display_name} ({sid}). "
                        f"Synonyms: {', '.join(spec.synonyms)}. "
                        f"Filter: {cs.filter_sql}. {spec.description}"
                    ).strip(),
                    tables=list(cs.required_tables),
                    column_refs=list(cs.column_refs),
                    join_pins=list(cs.join_pins),
                    synonyms=list(spec.synonyms),
                    metadata={"filter_sql": cs.filter_sql},
                )
            )

        for did, cd in compiled_dims.items():
            if cd.status != "active":
                drift_flagged.append(f"dimension:{did}")
                continue
            spec = mdl.dimensions[did]
            cards.append(
                SemanticRetrievalCard(
                    card_id=f"dimension:{did}",
                    object_type="dimension",
                    name=cd.display_name,
                    text=(
                        f"Dimension {cd.display_name} ({did}) bound to {', '.join(cd.column_refs)}. "
                        f"Join pins: {', '.join(cd.join_pins)}. "
                        f"Synonyms: {', '.join(spec.synonyms)}. {spec.description}"
                    ).strip(),
                    tables=list(cd.required_tables),
                    column_refs=list(cd.column_refs),
                    join_pins=list(cd.join_pins),
                    group_key=cd.role_group,
                    synonyms=list(spec.synonyms),
                    metadata={"expression_sql": cd.expression_sql},
                )
            )

        for mid, cm in compiled_metrics.items():
            if cm.status != "active":
                drift_flagged.append(f"metric:{mid}")
                continue
            spec = mdl.metrics[mid]
            cards.append(
                SemanticRetrievalCard(
                    card_id=f"metric:{mid}",
                    object_type="metric",
                    name=cm.display_name,
                    text=(
                        f"Metric {cm.display_name} ({mid}). "
                        f"Synonyms: {', '.join(spec.synonyms)}. "
                        f"Formula: {cm.expanded_formula_sql}. "
                        f"Filters: {' AND '.join(cm.required_filters_sql)}. {spec.description}"
                    ).strip(),
                    tables=list(cm.required_tables),
                    column_refs=list(cm.column_refs),
                    join_pins=list(cm.join_pins),
                    group_key=cm.metric_group,
                    synonyms=list(spec.synonyms),
                    metadata={
                        "expanded_formula_sql": cm.expanded_formula_sql,
                        "required_filters_sql": list(cm.required_filters_sql),
                        "entity_id": cm.entity_id,
                    },
                )
            )

        for gid, cg in compiled_goldens.items():
            if cg.status != "active":
                drift_flagged.append(f"golden_sql:{gid}")
                continue
            golden_cards.append(
                SemanticRetrievalCard(
                    card_id=f"golden_sql:{gid}",
                    object_type="golden_sql",
                    name=cg.question,
                    text=f"Golden SQL Q: {cg.question} | Tables: {', '.join(cg.tables_used)}",
                    tables=list(cg.tables_used),
                    column_refs=list(cg.column_refs),
                    join_pins=list(cg.join_pins),
                    metadata={"sql": cg.sql, "dialect": cg.dialect, "golden_id": gid},
                )
            )

        # Structured Table Cards (never raw DDL, PII `deny` columns strictly stripped)
        entity_by_table = {
            ce.base_table.lower(): mdl.entities[eid]
            for eid, ce in compiled_entities.items()
            if ce.status == "active"
        }
        for fq_name, tbl in sorted(ir.tables.items()):
            safe_cols: list[str] = []
            for cname, col in tbl.columns.items():
                col_ref = f"{fq_name}.{cname}".lower()
                if col_ref in pii_denied:
                    continue
                if col.stats.enum_values:
                    preview = ", ".join(ev.value for ev in col.stats.enum_values[:5])
                    safe_cols.append(f"{cname} [{preview}]")
                else:
                    safe_cols.append(cname)
            ent_spec = entity_by_table.get(fq_name.lower())
            ent_tag = (
                f" | Business Entity: {ent_spec.display_name} ({', '.join(ent_spec.synonyms)})"
                if ent_spec
                else ""
            )
            cards.append(
                SemanticRetrievalCard(
                    card_id=f"table:{fq_name}",
                    object_type="table",
                    name=tbl.table_name,
                    text=(
                        f"Table: {fq_name} | Role: {tbl.table_role}{ent_tag} | "
                        f"Key Columns: {', '.join(safe_cols)}. {tbl.comment or ''}"
                    ).strip(),
                    tables=[fq_name],
                    column_refs=[
                        f"{fq_name}.{c}"
                        for c in tbl.columns
                        if f"{fq_name}.{c}".lower() not in pii_denied
                    ],
                )
            )

        return CompiledLayer3Artifact(
            tenant_id=mdl.tenant_id,
            schema_version=ir.schema_version,
            mdl_version=mdl.mdl_version,
            serving_mode=mdl.serving_mode,
            entities=compiled_entities,
            segments=compiled_segments,
            dimensions=compiled_dims,
            metrics=compiled_metrics,
            golden_sqls=compiled_goldens,
            drift_flagged_ids=sorted(drift_flagged),
            retrieval_cards=cards,
            golden_sql_cards=golden_cards,
            pii_denied_columns=sorted(pii_denied),
        )

    @staticmethod
    def _infer_metric_groups(mdl: ComposableMDL) -> dict[str, str]:
        """Group metrics on the same entity sharing a business measure stem (excluding entity nouns)."""
        stopwords = {
            "total", "all", "count", "sum", "avg", "average", "by", "per",
            "of", "the", "net", "gross", "active", "completed", "value",
        }
        entity_tokens_by_id: dict[str, set[str]] = {}
        for eid, ent in mdl.entities.items():
            etoks: set[str] = set()
            for term in (eid, ent.display_name, ent.base_table.split(".")[-1], *ent.synonyms):
                for tok in _TOKEN_RE.findall(term.lower()):
                    etoks.add(tok)
                    if tok.endswith("s") and len(tok) > 3:
                        etoks.add(tok[:-1])
            entity_tokens_by_id[eid] = etoks

        token_buckets: dict[tuple[str, str], list[str]] = {}
        for mid, spec in mdl.metrics.items():
            entity_skip = entity_tokens_by_id.get(spec.entity_id, set())
            raw_terms = [spec.display_name, spec.metric_id, *spec.synonyms]
            tokens: set[str] = set()
            for term in raw_terms:
                for tok in _TOKEN_RE.findall(term.lower()):
                    if len(tok) >= 3 and tok not in stopwords and tok not in entity_skip:
                        tokens.add(tok)
            for tok in tokens:
                token_buckets.setdefault((spec.entity_id, tok), []).append(mid)

        groups: dict[str, str] = {}
        for (eid, tok), mids in sorted(token_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(mids) >= 2:
                for mid in mids:
                    groups.setdefault(mid, tok)
        return groups


def detect_mdl_drift(
    old_ir: CanonicalSchemaIR | None,
    new_ir: CanonicalSchemaIR,
    mdl: ComposableMDL,
    active_edges: Sequence[RelationshipEdge] | None = None,
) -> DriftReport:
    """Compute structural Layer 1 diff and check ALL 5 Layer 2 object kinds for drift."""
    old_tables = old_ir.tables if old_ir else {}
    new_tables = new_ir.tables

    added_tables = sorted(t for t in new_tables if t not in old_tables)
    dropped_tables = sorted(t for t in old_tables if t not in new_tables)
    modified_tables: list[str] = []
    added_columns: list[str] = []
    dropped_columns: list[str] = []
    type_changed_columns: dict[str, tuple[str, str]] = {}
    suggested_renames: dict[str, str] = {}

    for fq_name, new_t in sorted(new_tables.items()):
        if fq_name not in old_tables:
            continue
        old_t = old_tables[fq_name]
        old_fp = old_t.structural_fingerprint or old_t.compute_fingerprint()
        new_fp = new_t.structural_fingerprint or new_t.compute_fingerprint()
        if old_fp == new_fp:
            continue
        modified_tables.append(fq_name)
        old_cols = {c.lower(): col for c, col in old_t.columns.items()}
        new_cols = {c.lower(): col for c, col in new_t.columns.items()}
        t_dropped = [old_cols[k] for k in old_cols if k not in new_cols]
        t_added = [new_cols[k] for k in new_cols if k not in old_cols]

        for col in t_added:
            added_columns.append(f"{fq_name}.{col.name}")
        for col in t_dropped:
            dropped_columns.append(f"{fq_name}.{col.name}")

        for k in set(old_cols) & set(new_cols):
            if old_cols[k].type_family != new_cols[k].type_family:
                type_changed_columns[f"{fq_name}.{new_cols[k].name}"] = (
                    old_cols[k].type_family.value,
                    new_cols[k].type_family.value,
                )

        # Match dropped columns to type-compatible added columns for rename suggestions
        used_added: set[str] = set()
        for d_col in t_dropped:
            best_score = 0.0
            best_name: str | None = None
            for a_col in t_added:
                if a_col.name in used_added or a_col.type_family != d_col.type_family:
                    continue
                score = _token_jaccard(d_col.name, a_col.name)
                if score >= 0.33 and score > best_score:
                    best_score = score
                    best_name = a_col.name
            if best_name:
                suggested_renames[f"{fq_name}.{d_col.name}".lower()] = f"{fq_name}.{best_name}"
                used_added.add(best_name)

    valid_cols = {ref.lower() for ref in new_ir.all_column_refs()}
    broken_join_edges: list[str] = []
    valid_edge_keys: set[str] = set()
    if active_edges is not None:
        for edge in active_edges:
            edge_ok = True
            for pair in edge.join_pairs:
                if (
                    f"{edge.source_table}.{pair.src_col}".lower() not in valid_cols
                    or f"{edge.target_table}.{pair.dst_col}".lower() not in valid_cols
                ):
                    edge_ok = False
                    break
            if edge_ok:
                valid_edge_keys.add(edge.edge_id.lower())
                valid_edge_keys.add(edge.edge_name.lower())
                valid_edge_keys.add(edge.canonical_signature())
                if edge.role_alias:
                    valid_edge_keys.add(edge.role_alias.lower())
            else:
                broken_join_edges.append(edge.edge_name)

    impacted: list[ImpactedSemanticRef] = []
    for binding in mdl.to_binding_refs():
        missing: list[str] = []
        rename_hints: list[str] = []
        for cref in binding.column_refs:
            if cref.lower() not in valid_cols:
                missing.append(f"column:{cref}")
                hint = suggested_renames.get(cref.lower())
                if hint:
                    rename_hints.append(f"{cref} -> {hint}")
        if active_edges is not None:
            for pin in binding.join_pins:
                if pin.lower() not in valid_edge_keys:
                    missing.append(f"join_pin:{pin}")
        if missing:
            reason = f"Broken references: {', '.join(missing)}"
            if rename_hints:
                reason += f" (suggested renames: {', '.join(rename_hints)})"
            impacted.append(
                ImpactedSemanticRef(
                    object_kind=binding.object_kind,
                    object_id=binding.object_id,
                    reason=reason,
                    missing_refs=missing,
                    status="needs_review_drift",
                )
            )

    return DriftReport(
        added_tables=added_tables,
        dropped_tables=dropped_tables,
        modified_tables=sorted(modified_tables),
        added_columns=sorted(added_columns),
        dropped_columns=sorted(dropped_columns),
        type_changed_columns=type_changed_columns,
        broken_join_edges=sorted(broken_join_edges),
        impacted_semantics=impacted,
    )


__all__ = [
    "SemanticCycleError",
    "SemanticRetrievalCard",
    "CompiledEntity",
    "CompiledSegment",
    "CompiledDimension",
    "CompiledMetric",
    "CompiledGoldenSQL",
    "CompiledLayer3Artifact",
    "ComposableMDLCompiler",
    "detect_mdl_drift",
]
