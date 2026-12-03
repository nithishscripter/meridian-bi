"""Live 10-Row Semantic Preview Engine (M-H6).

Compiles draft or persisted Layer 2 ``MetricSpec``, ``SegmentSpec``, or ``DimensionSpec``
definitions into dialect-native SQL using:
  - ``ComposableMDLCompiler`` (recursive composed-metric & segment expansion),
  - ``SteinerJoinGraph.resolve_join_plan`` (deterministic join synthesis honoring pins,
    composite keys, and polymorphic discriminators), and
  - ``HardenedSQLASTGatekeeper(max_rows=10)`` (read-only enforcement, full catalog check,
    PII ``deny``/``mask`` rewriting, parameterized AST RLS ``:bound_tenant_id``, chasm trap
    detection, and dialect-aware outer ``LIMIT 10`` / ``TOP 10`` / ``FETCH FIRST 10``).

Executes the verified SQL against a read-only tenant DB adapter when provided and returns
structured preview rows without ever leaking raw PII or cross-tenant data.
"""

from __future__ import annotations

from typing import Any, Callable, Literal, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.context_engine.ast_gatekeeper import (
    GatekeeperResult,
    HardenedSQLASTGatekeeper,
)
from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph, SteinerJoinPlan
from meridian_bi.schema_ir.models import CanonicalSchemaIR
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantic_layer.compiler import ComposableMDLCompiler
from meridian_bi.semantic_layer.models import (
    ComposableMDL,
    DimensionSpec,
    MetricSpec,
    SegmentSpec,
)

ExecuteSQLFn = Callable[[str, dict[str, Any]], list[dict[str, Any]]]


class PreviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowed: bool
    kind: Literal["metric", "segment", "dimension"]
    object_id: str
    dialect: str
    raw_sql: str = ""
    compiled_sql: str = ""
    bound_params: dict[str, Any] = Field(default_factory=dict)
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    executed: bool = False
    join_path: list[str] = Field(default_factory=list)
    pii_columns_masked: list[str] = Field(default_factory=list)
    violations: list[dict[str, Any]] = Field(default_factory=list)
    fanout_warnings: list[str] = Field(default_factory=list)
    error: str | None = None


def _short_table(fqn: str, dialect: str) -> str:
    """Use short table name for SQLite ``main.tbl`` compatibility, FQN otherwise."""
    if dialect.lower() == "sqlite" and fqn.lower().startswith("main."):
        return fqn.split(".", 1)[1]
    return fqn


def _rewrite_table_refs_for_dialect(sql_expr: str, tables: Sequence[str], dialect: str) -> str:
    """Replace ``main.table.col`` with ``table.col`` when targeting SQLite."""
    out = sql_expr
    if dialect.lower() == "sqlite":
        for t in tables:
            if t.lower().startswith("main."):
                short = t.split(".", 1)[1]
                out = out.replace(f"{t}.", f"{short}.")
    return out


def _render_from_and_joins(
    base_table: str,
    join_plan: SteinerJoinPlan | None,
    dialect: str,
) -> tuple[str, list[str]]:
    """Build deterministic FROM + JOIN ... ON clauses from a ``SteinerJoinPlan``."""
    base_sql = _short_table(base_table, dialect)
    clauses: list[str] = [f"FROM {base_sql}"]
    join_names: list[str] = []
    if join_plan is None or not join_plan.edges:
        return " ".join(clauses), join_names

    visited: set[str] = {base_table}
    remaining = list(join_plan.edges)

    # Iteratively attach edges connected to the already-joined subgraph (BFS order)
    progressed = True
    while remaining and progressed:
        progressed = False
        next_rem = []
        for edge in remaining:
            src_in = edge.source_table in visited
            dst_in = edge.target_table in visited
            if src_in and dst_in:
                continue
            if src_in or dst_in:
                next_tbl = edge.target_table if src_in else edge.source_table
                visited.add(next_tbl)
                src_sql = _short_table(edge.source_table, dialect)
                dst_sql = _short_table(edge.target_table, dialect)
                on_parts = [f"{src_sql}.{jp.src_col} = {dst_sql}.{jp.dst_col}" for jp in edge.join_pairs]
                if edge.predicate_clause:
                    pred = _rewrite_table_refs_for_dialect(
                        edge.predicate_clause, [edge.source_table, edge.target_table], dialect
                    )
                    on_parts.append(pred)
                clauses.append(
                    f"LEFT JOIN {_short_table(next_tbl, dialect)} ON {' AND '.join(on_parts)}"
                )
                join_names.append(edge.edge_name)
                progressed = True
            else:
                next_rem.append(edge)
        remaining = next_rem

    return " ".join(clauses), join_names


class LivePreviewEngine:
    """Compiles, secures, and optionally executes 10-row live previews of MDL drafts."""

    def __init__(self, *, default_max_rows: int = 10) -> None:
        self.default_max_rows = max(1, min(default_max_rows, 50))
        self._compiler = ComposableMDLCompiler()

    def preview_metric(
        self,
        ctx: TenantContext,
        *,
        metric: MetricSpec,
        schema_ir: CanonicalSchemaIR,
        graph: SteinerJoinGraph,
        mdl: ComposableMDL,
        dialect: str = "postgres",
        isolation_mode: Literal["pooled_shared_db", "dedicated_db"] = "pooled_shared_db",
        group_by_dimension_ids: Sequence[str] = (),
        segment_ids: Sequence[str] = (),
        max_rows: int | None = None,
        execute_sql_fn: ExecuteSQLFn | None = None,
    ) -> PreviewResult:
        # Build a non-mutating scratch MDL containing the draft metric
        draft_mdl = ComposableMDL(
            tenant_id=mdl.tenant_id,
            mdl_version=mdl.mdl_version,
            serving_mode=mdl.serving_mode,
            fiscal_calendar=mdl.fiscal_calendar,
            pii_policies=list(mdl.pii_policies),
            entities=dict(mdl.entities),
            segments=dict(mdl.segments),
            dimensions=dict(mdl.dimensions),
            metrics={**mdl.metrics, metric.metric_id: metric},
            golden_sqls=dict(mdl.golden_sqls),
        )
        compiled = self._compiler.compile(schema_ir, graph, draft_mdl)
        cm = compiled.metrics.get(metric.metric_id)
        if cm is None or cm.status != "active":
            reasons = list(cm.drift_reasons) if cm else ["Metric failed compilation."]
            return PreviewResult(
                allowed=False,
                kind="metric",
                object_id=metric.metric_id,
                dialect=dialect,
                violations=[
                    {
                        "check_name": "semantic_compiler",
                        "code": "INVALID_OR_DRIFTED_METRIC",
                        "message": "; ".join(reasons),
                    }
                ],
                error="; ".join(reasons),
            )

        ent = draft_mdl.entities.get(cm.entity_id)
        if ent is None or ent.base_table not in schema_ir.tables:
            return PreviewResult(
                allowed=False,
                kind="metric",
                object_id=metric.metric_id,
                dialect=dialect,
                error=f"Entity '{cm.entity_id}' base table not found in schema.",
            )

        base_table = ent.base_table
        target_tables: list[str] = [base_table]
        for t in cm.required_tables:
            if t in schema_ir.tables and t not in target_tables:
                target_tables.append(t)
        join_pins: list[str] = list(cm.join_pins)
        where_clauses: list[str] = list(cm.required_filters_sql)

        # Attach requested segments
        for sid in segment_ids:
            cseg = compiled.segments.get(sid)
            if cseg is not None and cseg.status == "active":
                if cseg.filter_sql not in where_clauses:
                    where_clauses.append(cseg.filter_sql)
                for t in cseg.required_tables:
                    if t in schema_ir.tables and t not in target_tables:
                        target_tables.append(t)
                for jp in cseg.join_pins:
                    if jp not in join_pins:
                        join_pins.append(jp)

        # Attach requested GROUP BY dimensions
        select_items: list[str] = []
        group_by_items: list[str] = []
        for did in group_by_dimension_ids:
            cdim = compiled.dimensions.get(did)
            if cdim is None or cdim.status != "active":
                continue
            for t in cdim.required_tables:
                if t in schema_ir.tables and t not in target_tables:
                    target_tables.append(t)
            for jp in cdim.join_pins:
                if jp not in join_pins:
                    join_pins.append(jp)
            dim_expr = _rewrite_table_refs_for_dialect(cdim.expression_sql, target_tables, dialect)
            select_items.append(f"{dim_expr} AS {cdim.dimension_id}")
            group_by_items.append(dim_expr)

        metric_expr = _rewrite_table_refs_for_dialect(cm.expanded_formula_sql, target_tables, dialect)
        select_items.append(f"{metric_expr} AS {cm.metric_id}")

        join_plan = (
            graph.resolve_join_plan(
                target_tables,
                join_pins=join_pins,
                aggregated_tables=[base_table],
            )
            if len(target_tables) >= 2
            else None
        )
        all_tables = list(join_plan.all_tables) if join_plan else target_tables
        from_sql, join_names = _render_from_and_joins(base_table, join_plan, dialect)

        parts = [f"SELECT {', '.join(select_items)}", from_sql]
        if where_clauses:
            rewritten_wheres = [
                f"({_rewrite_table_refs_for_dialect(w, all_tables, dialect)})"
                for w in where_clauses
            ]
            parts.append(f"WHERE {' AND '.join(rewritten_wheres)}")
        if group_by_items:
            parts.append(f"GROUP BY {', '.join(group_by_items)}")
        raw_sql = " ".join(parts)

        return self._secure_and_execute(
            ctx=ctx,
            kind="metric",
            object_id=metric.metric_id,
            raw_sql=raw_sql,
            schema_ir=schema_ir,
            graph=graph,
            mdl=draft_mdl,
            dialect=dialect,
            isolation_mode=isolation_mode,
            join_names=join_names,
            join_plan=join_plan,
            max_rows=max_rows,
            execute_sql_fn=execute_sql_fn,
        )

    def preview_segment(
        self,
        ctx: TenantContext,
        *,
        segment: SegmentSpec,
        schema_ir: CanonicalSchemaIR,
        graph: SteinerJoinGraph,
        mdl: ComposableMDL,
        dialect: str = "postgres",
        isolation_mode: Literal["pooled_shared_db", "dedicated_db"] = "pooled_shared_db",
        max_rows: int | None = None,
        execute_sql_fn: ExecuteSQLFn | None = None,
    ) -> PreviewResult:
        draft_mdl = ComposableMDL(
            tenant_id=mdl.tenant_id,
            mdl_version=mdl.mdl_version,
            serving_mode=mdl.serving_mode,
            fiscal_calendar=mdl.fiscal_calendar,
            pii_policies=list(mdl.pii_policies),
            entities=dict(mdl.entities),
            segments={**mdl.segments, segment.segment_id: segment},
            dimensions=dict(mdl.dimensions),
            metrics=dict(mdl.metrics),
            golden_sqls=dict(mdl.golden_sqls),
        )
        compiled = self._compiler.compile(schema_ir, graph, draft_mdl)
        cseg = compiled.segments.get(segment.segment_id)
        if cseg is None or cseg.status != "active":
            reasons = list(cseg.drift_reasons) if cseg else ["Segment failed compilation."]
            return PreviewResult(
                allowed=False,
                kind="segment",
                object_id=segment.segment_id,
                dialect=dialect,
                violations=[
                    {
                        "check_name": "semantic_compiler",
                        "code": "INVALID_OR_DRIFTED_SEGMENT",
                        "message": "; ".join(reasons),
                    }
                ],
                error="; ".join(reasons),
            )

        ent = draft_mdl.entities.get(cseg.entity_id)
        if ent is None or ent.base_table not in schema_ir.tables:
            return PreviewResult(
                allowed=False,
                kind="segment",
                object_id=segment.segment_id,
                dialect=dialect,
                error=f"Entity '{cseg.entity_id}' base table not found in schema.",
            )

        base_table = ent.base_table
        target_tables = [base_table]
        for t in cseg.required_tables:
            if t in schema_ir.tables and t not in target_tables:
                target_tables.append(t)

        join_plan = (
            graph.resolve_join_plan(target_tables, join_pins=list(cseg.join_pins))
            if len(target_tables) >= 2
            else None
        )
        all_tables = list(join_plan.all_tables) if join_plan else target_tables
        from_sql, join_names = _render_from_and_joins(base_table, join_plan, dialect)
        # Select base table columns via `base_table.*` so the gatekeeper strips PII `deny` & masks `mask`!
        base_sql = _short_table(base_table, dialect)
        where_sql = _rewrite_table_refs_for_dialect(cseg.filter_sql, all_tables, dialect)
        raw_sql = f"SELECT {base_sql}.* {from_sql} WHERE ({where_sql})"

        return self._secure_and_execute(
            ctx=ctx,
            kind="segment",
            object_id=segment.segment_id,
            raw_sql=raw_sql,
            schema_ir=schema_ir,
            graph=graph,
            mdl=draft_mdl,
            dialect=dialect,
            isolation_mode=isolation_mode,
            join_names=join_names,
            join_plan=join_plan,
            max_rows=max_rows,
            execute_sql_fn=execute_sql_fn,
        )

    def preview_dimension(
        self,
        ctx: TenantContext,
        *,
        dimension: DimensionSpec,
        schema_ir: CanonicalSchemaIR,
        graph: SteinerJoinGraph,
        mdl: ComposableMDL,
        dialect: str = "postgres",
        isolation_mode: Literal["pooled_shared_db", "dedicated_db"] = "pooled_shared_db",
        max_rows: int | None = None,
        execute_sql_fn: ExecuteSQLFn | None = None,
    ) -> PreviewResult:
        draft_mdl = ComposableMDL(
            tenant_id=mdl.tenant_id,
            mdl_version=mdl.mdl_version,
            serving_mode=mdl.serving_mode,
            fiscal_calendar=mdl.fiscal_calendar,
            pii_policies=list(mdl.pii_policies),
            entities=dict(mdl.entities),
            segments=dict(mdl.segments),
            dimensions={**mdl.dimensions, dimension.dimension_id: dimension},
            metrics=dict(mdl.metrics),
            golden_sqls=dict(mdl.golden_sqls),
        )
        compiled = self._compiler.compile(schema_ir, graph, draft_mdl)
        cdim = compiled.dimensions.get(dimension.dimension_id)
        if cdim is None or cdim.status != "active":
            reasons = list(cdim.drift_reasons) if cdim else ["Dimension failed compilation."]
            return PreviewResult(
                allowed=False,
                kind="dimension",
                object_id=dimension.dimension_id,
                dialect=dialect,
                violations=[
                    {
                        "check_name": "semantic_compiler",
                        "code": "INVALID_OR_DRIFTED_DIMENSION",
                        "message": "; ".join(reasons),
                    }
                ],
                error="; ".join(reasons),
            )

        ent = draft_mdl.entities.get(cdim.entity_id)
        if ent is None or ent.base_table not in schema_ir.tables:
            return PreviewResult(
                allowed=False,
                kind="dimension",
                object_id=dimension.dimension_id,
                dialect=dialect,
                error=f"Entity '{cdim.entity_id}' base table not found in schema.",
            )

        base_table = ent.base_table
        target_tables = [base_table]
        for t in cdim.required_tables:
            if t in schema_ir.tables and t not in target_tables:
                target_tables.append(t)

        join_plan = (
            graph.resolve_join_plan(target_tables, join_pins=list(cdim.join_pins))
            if len(target_tables) >= 2
            else None
        )
        all_tables = list(join_plan.all_tables) if join_plan else target_tables
        from_sql, join_names = _render_from_and_joins(base_table, join_plan, dialect)
        dim_expr = _rewrite_table_refs_for_dialect(cdim.expression_sql, all_tables, dialect)
        raw_sql = (
            f"SELECT {dim_expr} AS {cdim.dimension_id}, COUNT(*) AS row_count "
            f"{from_sql} GROUP BY {dim_expr}"
        )

        return self._secure_and_execute(
            ctx=ctx,
            kind="dimension",
            object_id=dimension.dimension_id,
            raw_sql=raw_sql,
            schema_ir=schema_ir,
            graph=graph,
            mdl=draft_mdl,
            dialect=dialect,
            isolation_mode=isolation_mode,
            join_names=join_names,
            join_plan=join_plan,
            max_rows=max_rows,
            execute_sql_fn=execute_sql_fn,
        )

    def _secure_and_execute(
        self,
        *,
        ctx: TenantContext,
        kind: Literal["metric", "segment", "dimension"],
        object_id: str,
        raw_sql: str,
        schema_ir: CanonicalSchemaIR,
        graph: SteinerJoinGraph,
        mdl: ComposableMDL,
        dialect: str,
        isolation_mode: Literal["pooled_shared_db", "dedicated_db"],
        join_names: list[str],
        join_plan: SteinerJoinPlan | None,
        max_rows: int | None,
        execute_sql_fn: ExecuteSQLFn | None,
    ) -> PreviewResult:
        limit = max(1, min(max_rows if max_rows is not None else self.default_max_rows, 50))
        gk = HardenedSQLASTGatekeeper(default_limit=limit)
        gk_res: GatekeeperResult = gk.validate_and_rewrite(
            raw_sql,
            dialect=dialect,
            schema_ir=schema_ir,
            graph=graph,
            pii_policies=mdl.pii_policies,
            tenant_id=ctx.tenant_id,
            enforce_rls=(isolation_mode == "pooled_shared_db"),
            max_rows=limit,
        )
        fanout_warnings = (
            [w.directive for w in join_plan.fanout_warnings] if join_plan else []
        )
        if not gk_res.allowed:
            return PreviewResult(
                allowed=False,
                kind=kind,
                object_id=object_id,
                dialect=dialect,
                raw_sql=raw_sql,
                compiled_sql=gk_res.rewritten_sql,
                bound_params=dict(gk_res.bound_params),
                join_path=join_names,
                pii_columns_masked=list(gk_res.pii_columns_masked),
                violations=[v.model_dump() for v in gk_res.violations],
                fanout_warnings=fanout_warnings,
                error="; ".join(v.message for v in gk_res.violations),
            )

        rows: list[dict[str, Any]] = []
        columns: list[str] = []
        executed = False
        error: str | None = None
        if execute_sql_fn is not None:
            try:
                rows = list(execute_sql_fn(gk_res.rewritten_sql, dict(gk_res.bound_params)))[:limit]
                if rows:
                    columns = list(rows[0].keys())
                executed = True
            except Exception as exc:
                error = f"Preview SQL execution error: {exc}"

        return PreviewResult(
            allowed=error is None,
            kind=kind,
            object_id=object_id,
            dialect=dialect,
            raw_sql=raw_sql,
            compiled_sql=gk_res.rewritten_sql,
            bound_params=dict(gk_res.bound_params),
            columns=columns,
            rows=rows,
            row_count=len(rows),
            executed=executed,
            join_path=join_names,
            pii_columns_masked=list(gk_res.pii_columns_masked),
            violations=[],
            fanout_warnings=fanout_warnings,
            error=error,
        )


__all__ = [
    "ExecuteSQLFn",
    "PreviewResult",
    "LivePreviewEngine",
]
