"""Deterministic Layer 3 MDL-to-Cube Core YAML Compiler (M4.1).

Compiles:
  - `EntitySpec` + `TableIR` -> `cubes/<entity_id>.yml`
  - `SegmentSpec` -> Cube `segments`
  - `DimensionSpec` (with `join_pins`) -> Cube `dimensions` + `joins`
  - `MetricSpec` (base & composed) -> Cube `measures` (with symmetric aggregates)
  - `pii_policies` -> `public: false` exclusions
  - Tenant security context -> `cube.js` `contextToAppId` & `queryRewrite` snippet
  - Curated `views/<tenant_slug>_analytics.yml`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from meridian_bi.engine.join_graph import WeightedJoinGraph
from meridian_bi.engine.schema_ir import CanonicalSchemaIR, JoinEdge
from meridian_bi.semantics.composable_mdl import CompiledSemanticArtifact, Layer2SemanticSpec


def _to_yaml(obj: Any, indent: int = 0) -> str:
    """Deterministic zero-dependency YAML emitter."""
    pad = "  " * indent
    if isinstance(obj, dict):
        lines: list[str] = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}:")
                lines.append(_to_yaml(v, indent + 1))
            elif isinstance(v, bool):
                lines.append(f"{pad}{k}: {'true' if v else 'false'}")
            elif v is None:
                lines.append(f"{pad}{k}: null")
            elif isinstance(v, (int, float)):
                lines.append(f"{pad}{k}: {v}")
            else:
                escaped = str(v).replace('"', '\\"')
                lines.append(f'{pad}{k}: "{escaped}"')
        return "\n".join(lines)
    if isinstance(obj, list):
        lines = []
        for item in obj:
            if isinstance(item, dict):
                first = True
                for k, v in item.items():
                    prefix = f"{pad}- " if first else f"{pad}  "
                    first = False
                    if isinstance(v, (dict, list)):
                        lines.append(f"{prefix}{k}:")
                        lines.append(_to_yaml(v, indent + 2))
                    elif isinstance(v, bool):
                        lines.append(f"{prefix}{k}: {'true' if v else 'false'}")
                    elif isinstance(v, (int, float)):
                        lines.append(f"{prefix}{k}: {v}")
                    else:
                        escaped = str(v).replace('"', '\\"')
                        lines.append(f'{prefix}{k}: "{escaped}"')
            else:
                escaped = str(item).replace('"', '\\"')
                lines.append(f'{pad}- "{escaped}"')
        return "\n".join(lines)
    return f"{pad}{obj}"


@dataclass(frozen=True)
class CubeFileArtifact:
    path: str
    content: str
    parsed: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CubeCompiledBundle:
    tenant_id: str
    cubes: tuple[CubeFileArtifact, ...]
    views: tuple[CubeFileArtifact, ...]
    cube_js_security_config: str


class CubeCoreCompiler:
    """Pure deterministic compiler from Layer 1 + Layer 2 + Layer 3 into Cube Core YAML."""

    def compile(
        self,
        schema_ir: CanonicalSchemaIR,
        join_graph: WeightedJoinGraph,
        layer2: Layer2SemanticSpec,
        compiled_l3: CompiledSemanticArtifact,
        pii_policies: Optional[dict[str, str]] = None,
    ) -> CubeCompiledBundle:
        policies = {k.lower(): v.lower() for k, v in (pii_policies or {}).items()}
        table_to_entity = {e.table_fqn.lower(): e for e in layer2.entities.values()}

        cube_files: list[CubeFileArtifact] = []
        view_cubes: list[dict[str, Any]] = []

        for entity in sorted(layer2.entities.values(), key=lambda e: e.entity_id):
            tbl = schema_ir.get_table(entity.table_fqn)
            pk_cols = list(entity.primary_key_cols) or (
                list(tbl.inferred_pk_columns) if tbl else ["id"]
            )
            pk_col = pk_cols[0] if pk_cols else "id"

            # Joins originating from this entity's table
            joins_list: list[dict[str, Any]] = []
            for edge in join_graph.edges:
                if edge.src_table.lower() == entity.table_fqn.lower():
                    target_ent = table_to_entity.get(edge.dst_table.lower())
                    target_name = target_ent.entity_id if target_ent else edge.dst_table.split(".")[-1]
                    rel = "many_to_one" if edge.cardinality == "N:1" else "one_to_one"
                    on_sql = edge.to_sql_on_clause(
                        src_alias="{CUBE}", dst_alias=f"{{{target_name}}}"
                    )
                    joins_list.append(
                        {
                            "name": target_name,
                            "relationship": rel,
                            "sql": on_sql,
                        }
                    )

            # Dimensions (including PII public: false exclusions)
            dims_list: list[dict[str, Any]] = []
            if tbl:
                for col in tbl.columns:
                    col_key_full = f"{tbl.fqn}.{col.name}".lower()
                    col_key_short = f"{tbl.short_name}.{col.name}".lower()
                    pol = policies.get(col_key_full) or policies.get(col_key_short)
                    is_pk = col.name in pk_cols or col.is_explicit_pk
                    tf = col.type_family.value if hasattr(col.type_family, "value") else str(col.type_family)
                    cube_type = "number" if tf in ("INT", "FLOAT", "DECIMAL") else (
                        "time" if tf in ("DATE", "TIMESTAMP") else "string"
                    )
                    dim_entry: dict[str, Any] = {
                        "name": col.name,
                        "sql": f"{{CUBE}}.{col.name}",
                        "type": cube_type,
                    }
                    if is_pk:
                        dim_entry["primary_key"] = True
                    if pol in ("deny", "mask"):
                        dim_entry["public"] = False
                    dims_list.append(dim_entry)

            # Segments for this table
            segs_list: list[dict[str, Any]] = []
            for seg in layer2.segments.values():
                if seg.table_fqn.lower() == entity.table_fqn.lower():
                    segs_list.append(
                        {
                            "name": seg.segment_id,
                            "title": seg.name,
                            "sql": seg.filter_sql,
                        }
                    )

            # Measures (active metrics belonging to this entity)
            measures_list: list[dict[str, Any]] = []
            for m_id, cm in compiled_l3.active_metrics().items():
                spec = layer2.metrics.get(m_id)
                if spec is None or spec.entity_id != entity.entity_id:
                    continue
                m_type = "number" if cm.composed_dependencies else self._infer_cube_measure_type(cm.expanded_formula_sql)
                measure_entry: dict[str, Any] = {
                    "name": m_id,
                    "title": cm.name,
                    "type": m_type,
                    "sql": cm.expanded_formula_sql,
                }
                if cm.required_filters_sql:
                    measure_entry["filters"] = [{"sql": f} for f in cm.required_filters_sql]
                measures_list.append(measure_entry)

            cube_doc: dict[str, Any] = {
                "cubes": [
                    {
                        "name": entity.entity_id,
                        "sql_table": entity.table_fqn,
                        "title": entity.name,
                        **({"joins": joins_list} if joins_list else {}),
                        "dimensions": dims_list,
                        **({"measures": measures_list} if measures_list else {}),
                        **({"segments": segs_list} if segs_list else {}),
                    }
                ]
            }
            cube_files.append(
                CubeFileArtifact(
                    path=f"cubes/{entity.entity_id}.yml",
                    content=_to_yaml(cube_doc),
                    parsed=cube_doc,
                )
            )
            view_cubes.append({"join_path": entity.entity_id, "includes": "*"})

        view_doc = {
            "views": [
                {
                    "name": f"tenant_{schema_ir.tenant_id[:8]}_analytics",
                    "cubes": view_cubes,
                }
            ]
        }
        view_artifact = CubeFileArtifact(
            path=f"views/tenant_{schema_ir.tenant_id[:8]}_analytics.yml",
            content=_to_yaml(view_doc),
            parsed=view_doc,
        )

        security_js = (
            "module.exports = {\n"
            "  contextToAppId: ({ securityContext }) => `MERIDIAN_${securityContext.tenant_id}`,\n"
            "  queryRewrite: (query, { securityContext }) => {\n"
            "    query.filters.push({\n"
            "      member: 'tenant_id',\n"
            "      operator: 'equals',\n"
            "      values: [securityContext.tenant_id],\n"
            "    });\n"
            "    return query;\n"
            "  },\n"
            "};\n"
        )

        return CubeCompiledBundle(
            tenant_id=schema_ir.tenant_id,
            cubes=tuple(cube_files),
            views=(view_artifact,),
            cube_js_security_config=security_js,
        )

    def _infer_cube_measure_type(self, formula_sql: str) -> str:
        up = formula_sql.upper()
        if "COUNT(" in up:
            return "count"
        if "AVG(" in up:
            return "avg"
        if "MIN(" in up:
            return "min"
        if "MAX(" in up:
            return "max"
        return "sum"
