"""Hardened Cube Core YAML Compiler & Graph-Driven Multi-Fact Symmetric Aggregate Router.

Fixes all Cube Core audit defects:
  - Emits unique join names for role-playing edges (e.g. ``shipping_address``, ``billing_address``)
    instead of duplicate target table names.
  - Strips outer ``SUM(...)`` / ``COUNT(...)`` / ``AVG(...)`` wrappers when emitting Cube
    ``type: sum`` / ``count`` / ``avg`` measures so Cube never double-aggregates.
  - Compiles Layer 2 join-pinned ``DimensionSpec`` objects into Cube dimensions.
  - Emits valid ``queryRewrite`` tenant security context using Cube ``cube_name.tenant_id``
    members (not bare ``member: 'tenant_id'``).
  - Builds graph-driven ``FULL OUTER JOIN`` / dimension-spine symmetric aggregate SQL using
    ``SteinerJoinGraph`` edges (never hardcoding ``dim.rstrip('s') + '_id'``) and applies
    parameterized RLS on both facts AND the dimension spine!
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph
from meridian_bi.relation_engine.discovery import ensure_canonical_ir
from meridian_bi.schema_ir.models import CanonicalSchemaIR, RelationshipEdge
from meridian_bi.semantic_layer.compiler import CompiledLayer3Artifact
from meridian_bi.semantic_layer.models import ComposableMDL

_OUTER_AGG_RE = re.compile(
    r"^\s*(SUM|COUNT|AVG|MIN|MAX)\s*\((.*)\)\s*$", re.IGNORECASE | re.DOTALL
)


class CompiledCubeBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    cubes_yaml: dict[str, str] = Field(default_factory=dict)
    views_yaml: dict[str, str] = Field(default_factory=dict)
    cube_js_security_config: str = ""


class HardenedCubeCoreCompiler:
    """Compiles canonical Layer 1 IR + SteinerJoinGraph + Layer 3 Artifact into valid Cube YAML."""

    def compile(
        self,
        schema_ir: CanonicalSchemaIR | Any,
        graph: SteinerJoinGraph | Any,
        mdl: ComposableMDL,
        artifact: CompiledLayer3Artifact,
    ) -> CompiledCubeBundle:
        ir = ensure_canonical_ir(schema_ir)
        steiner: SteinerJoinGraph = (
            graph.to_steiner_graph() if hasattr(graph, "to_steiner_graph") else graph
        )
        pii_denied = {c.lower() for c in artifact.pii_denied_columns}
        cubes_yaml: dict[str, str] = {}
        rls_cubes: list[str] = []

        for fq, tbl in sorted(ir.tables.items()):
            cube_name = tbl.table_name
            lines: list[str] = [
                "cubes:",
                f"  - name: {cube_name}",
                f"    sql_table: {fq}",
                "",
                "    joins:",
            ]

            # Unique join names (role_alias or edge_name prevents duplicate role-playing keys!)
            seen_join_names: set[str] = set()
            outgoing = [e for e in steiner.edges if e.source_table == fq]
            for edge in outgoing:
                tgt_short = edge.target_table.split(".")[-1]
                base_jname = edge.role_alias or tgt_short
                jname = base_jname
                if jname in seen_join_names:
                    jname = edge.edge_name
                seen_join_names.add(jname)
                rel = "many_to_one" if edge.cardinality == "N:1" else ("one_to_one" if edge.cardinality == "1:1" else "one_to_many")
                on_parts = [f"{{CUBE}}.{jp.src_col} = {{{jname}}}.{jp.dst_col}" for jp in edge.join_pairs]
                if edge.predicate_clause:
                    on_parts.append(f"{{CUBE}}.{edge.predicate_clause}")
                lines.append(f"      - name: {jname}")
                lines.append(f"        relationship: {rel}")
                lines.append(f"        sql: \"{' AND '.join(on_parts)}\"")
            if not outgoing:
                lines.pop()  # remove empty joins header

            # Measures from active compiled metrics anchored on this table
            table_metrics = [
                cm
                for cm in artifact.active_metrics().values()
                if cm.required_tables and (
                    mdl.entities.get(cm.entity_id) is not None
                    and mdl.entities[cm.entity_id].base_table == fq
                )
            ]
            if table_metrics:
                lines.append("")
                lines.append("    measures:")
                for cm in table_metrics:
                    m_type, inner_sql = self._unwrap_measure(cm.expanded_formula_sql, fq)
                    lines.append(f"      - name: {cm.metric_id}")
                    lines.append(f"        type: {m_type}")
                    lines.append(f"        sql: \"{inner_sql}\"")
                    if cm.required_filters_sql:
                        lines.append("        filters:")
                        for flt in cm.required_filters_sql:
                            lines.append(f"          - sql: \"{flt.replace(fq + '.', '{CUBE}.')}\"")

            # Dimensions: physical non-denied columns + Layer 2 join-pinned dimensions
            lines.append("")
            lines.append("    dimensions:")
            pk_set = {c.lower() for pk in tbl.explicit_pks for c in pk}
            if getattr(tbl, "rls_column", None) or "tenant_id" in tbl.columns:
                rls_cubes.append(cube_name)
            for cname, col in tbl.columns.items():
                is_denied = f"{fq}.{cname}".lower() in pii_denied
                ctype = (
                    "time"
                    if col.type_family.value in ("DATE", "TIMESTAMP")
                    else ("number" if col.type_family.value in ("INT", "FLOAT", "DECIMAL") else "string")
                )
                lines.append(f"      - name: {cname}")
                lines.append(f"        sql: {cname}")
                lines.append(f"        type: {ctype}")
                if cname.lower() in pk_set:
                    lines.append("        primary_key: true")
                if is_denied:
                    lines.append("        public: false")

            # Layer 2 join-pinned dimensions anchored on this entity
            for cd in artifact.active_dimensions().values():
                ent = mdl.entities.get(cd.entity_id)
                if ent is None or ent.base_table != fq:
                    continue
                if cd.dimension_id in tbl.columns:
                    continue
                pin_ref = cd.expression_sql
                if cd.join_pins:
                    pinned_edge = next(
                        (e for e in outgoing if e.edge_name in cd.join_pins or (e.role_alias and e.role_alias in cd.join_pins)),
                        None,
                    )
                    if pinned_edge is not None:
                        j_alias = pinned_edge.role_alias or pinned_edge.target_table.split(".")[-1]
                        target_col = cd.expression_sql.split(".")[-1]
                        pin_ref = f"{{{j_alias}}}.{target_col}"
                lines.append(f"      - name: {cd.dimension_id}")
                lines.append(f"        sql: \"{pin_ref}\"")
                lines.append("        type: string")

            cubes_yaml[f"cubes/{cube_name}.yml"] = "\n".join(lines) + "\n"

        # Valid tenant security config with cube-qualified tenant_id members
        cube_list = ", ".join(f"'{c}'" for c in sorted(set(rls_cubes)))
        sec_js = (
            "module.exports = {\n"
            "  contextToAppId: ({ securityContext }) => `MERIDIAN_T_${securityContext.tenantId}`,\n"
            "  queryRewrite: (query, { securityContext }) => {\n"
            f"    const rlsCubes = new Set([{cube_list}]);\n"
            "    const activeCubes = new Set([\n"
            "      ...(query.measures || []),\n"
            "      ...(query.dimensions || []),\n"
            "    ].map((m) => m.split('.')[0]).filter((c) => rlsCubes.has(c)));\n"
            "    query.filters = query.filters || [];\n"
            "    for (const cube of activeCubes) {\n"
            "      query.filters.push({\n"
            "        member: `${cube}.tenant_id`,\n"
            "        operator: 'equals',\n"
            "        values: [securityContext.tenantId],\n"
            "      });\n"
            "    }\n"
            "    return query;\n"
            "  },\n"
            "};\n"
        )

        return CompiledCubeBundle(
            tenant_id=mdl.tenant_id,
            cubes_yaml=cubes_yaml,
            views_yaml={},
            cube_js_security_config=sec_js,
        )

    @staticmethod
    def _unwrap_measure(formula_sql: str, base_fq: str) -> tuple[str, str]:
        """Unwrap outer SUM/COUNT/AVG/MIN/MAX so Cube YAML never double-aggregates."""
        m = _OUTER_AGG_RE.match(formula_sql.strip())
        if m:
            func = m.group(1).lower()
            inner = m.group(2).strip().replace(f"{base_fq}.", "{CUBE}.")
            return func, inner
        return "number", formula_sql.strip().replace(f"{base_fq}.", "{CUBE}.")


class HardenedCubeSymmetricRouter:
    """Builds graph-driven multi-fact symmetric aggregate SQL using dimension spine + CTEs."""

    def build_symmetric_aggregate_sql(
        self,
        *,
        dim_table: str,
        dim_col: str,
        fact_metrics: Sequence[tuple[str, str, str]],  # (fact_table_fqn, metric_alias, agg_expr)
        graph: SteinerJoinGraph | Any,
        schema_ir: CanonicalSchemaIR | Any,
        enforce_rls: bool = False,
        rls_param_name: str = "bound_tenant_id",
        limit: int = 1000,
    ) -> str:
        """Build a chasm-safe pre-aggregated CTE query joined to the dimension spine via real graph edges."""
        ir = ensure_canonical_ir(schema_ir)
        steiner: SteinerJoinGraph = (
            graph.to_steiner_graph() if hasattr(graph, "to_steiner_graph") else graph
        )
        dim_ir = ir.tables.get(dim_table)
        if dim_ir is None:
            raise ValueError(f"Unknown dimension table '{dim_table}'.")

        # Determine dimension spine PK / join key from actual Steiner edges
        ctes: list[str] = []
        cte_joins: list[str] = []
        select_cols: list[str] = [f"d.{dim_col}"]
        dim_rls_attr = getattr(dim_ir, "rls_column", None)
        dim_has_rls = bool(dim_rls_attr or "tenant_id" in dim_ir.columns)
        dim_rls_col = dim_rls_attr or ("tenant_id" if "tenant_id" in dim_ir.columns else None)

        for idx, (fact_tbl, metric_alias, agg_expr) in enumerate(fact_metrics):
            edge = self._find_connecting_edge(steiner, fact_tbl, dim_table)
            if edge is None:
                raise ValueError(
                    f"No active SteinerJoinGraph edge connects '{fact_tbl}' to '{dim_table}'."
                )
            if edge.source_table == fact_tbl and edge.target_table == dim_table:
                fact_keys = [jp.src_col for jp in edge.join_pairs]
                dim_keys = [jp.dst_col for jp in edge.join_pairs]
            else:
                fact_keys = [jp.dst_col for jp in edge.join_pairs]
                dim_keys = [jp.src_col for jp in edge.join_pairs]

            fact_ir = ir.tables.get(fact_tbl)
            fact_rls_col = (
                getattr(fact_ir, "rls_column", None) or ("tenant_id" if "tenant_id" in fact_ir.columns else None)
                if fact_ir is not None
                else None
            )
            rls_where = (
                f" WHERE f.{fact_rls_col} = :{rls_param_name}"
                if (enforce_rls and fact_rls_col)
                else ""
            )

            cte_name = f"fact_agg_{idx}"
            key_select = ", ".join(f"f.{k} AS __k_{j}" for j, k in enumerate(fact_keys))
            key_group = ", ".join(f"f.{k}" for k in fact_keys)
            # Re-qualify base table refs to alias `f.` inside CTE
            norm_expr = agg_expr.replace(f"{fact_tbl}.", "f.").replace(
                f"{fact_tbl.split('.')[-1]}.", "f."
            )
            ctes.append(
                f"{cte_name} AS (\n"
                f"    SELECT {key_select}, {norm_expr} AS {metric_alias}\n"
                f"    FROM {fact_tbl} f{rls_where}\n"
                f"    GROUP BY {key_group}\n"
                f")"
            )
            on_cond = " AND ".join(
                f"d.{dk} = {cte_name}.__k_{j}" for j, dk in enumerate(dim_keys)
            )
            cte_joins.append(f"LEFT JOIN {cte_name} ON {on_cond}")
            select_cols.append(f"COALESCE({cte_name}.{metric_alias}, 0) AS {metric_alias}")

        dim_where = (
            f"\nWHERE d.{dim_rls_col} = :{rls_param_name}"
            if (enforce_rls and dim_has_rls and dim_rls_col)
            else ""
        )
        # Keep rows where at least one fact has data (preserves both fact1-only and fact2-only keys!)
        presence_checks = " OR ".join(
            f"fact_agg_{i}.__k_0 IS NOT NULL" for i in range(len(fact_metrics))
        )
        if dim_where:
            dim_where += f" AND ({presence_checks})"
        else:
            dim_where = f"\nWHERE ({presence_checks})"

        sql = (
            "WITH\n"
            + ",\n".join(ctes)
            + f"\nSELECT {', '.join(select_cols)}\n"
            + f"FROM {dim_table} d\n"
            + "\n".join(cte_joins)
            + dim_where
            + f"\nLIMIT {limit}"
        )
        return sql

    @staticmethod
    def _find_connecting_edge(
        graph: SteinerJoinGraph, table_a: str, table_b: str
    ) -> RelationshipEdge | None:
        for edge in graph.edges:
            if (edge.source_table == table_a and edge.target_table == table_b) or (
                edge.source_table == table_b and edge.target_table == table_a
            ):
                return edge
        return None


__all__ = [
    "CompiledCubeBundle",
    "HardenedCubeCoreCompiler",
    "HardenedCubeSymmetricRouter",
]
