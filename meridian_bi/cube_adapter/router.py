"""Cube SQL API Query Router with Multi-Fact Symmetric Aggregates (M4.2).

When `serving_mode == "cube_adapter"`, routes multi-fact or semantic measure
queries through Cube's SQL API with strict `securityContext` (`tenant_id`),
or executes via symmetric pre-aggregated CTEs in hermetic/embedded mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from meridian_bi.cube_adapter.compiler import CubeCompiledBundle
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantics.composable_mdl import CompiledSemanticArtifact, Layer2SemanticSpec


CubeTransportFn = Callable[[str, dict[str, Any]], list[dict[str, Any]]]


@dataclass(frozen=True)
class CubeExecutionResult:
    serving_mode: str
    tenant_id: str
    sql_executed: str
    security_context: dict[str, str]
    symmetric_aggregate_ctes: tuple[str, ...]
    rows: list[dict[str, Any]] = field(default_factory=list)


class CubeSQLRouter:
    """Routes `cube_adapter` queries with tenant securityContext & symmetric aggregates."""

    def __init__(self, transport_fn: Optional[CubeTransportFn] = None) -> None:
        self._transport_fn = transport_fn

    def build_symmetric_aggregate_sql(
        self,
        ctx: TenantContext,
        measure_ids: list[str],
        group_by_col: str,
        layer2: Layer2SemanticSpec,
        compiled_l3: CompiledSemanticArtifact,
        isolation_mode: str = "pooled_shared_db",
    ) -> tuple[str, tuple[str, ...]]:
        """Generates chasm-proof symmetric aggregate CTEs across multiple fact cubes."""
        active = compiled_l3.active_metrics()
        ctes: list[str] = []
        cte_names: list[str] = []
        dim_short = group_by_col.split(".")[-1]

        for m_id in measure_ids:
            cm = active.get(m_id)
            spec = layer2.metrics.get(m_id)
            if cm is None or spec is None:
                raise ValueError(f"Metric '{m_id}' is not active in Layer 3.")
            ent = layer2.entities[spec.entity_id]
            tbl_fqn = ent.table_fqn
            cte_name = f"cte_{m_id}"
            cte_names.append(cte_name)

            where_parts: list[str] = list(cm.required_filters_sql)
            if isolation_mode == "pooled_shared_db":
                where_parts.append(f"{tbl_fqn}.tenant_id = '{ctx.tenant_id}'")
            where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""

            # Pre-aggregate each fact table independently at the shared dimension grain
            join_clause = ""
            dim_tbl = ".".join(group_by_col.split(".")[:-1])
            if dim_tbl and dim_tbl.lower() != tbl_fqn.lower():
                # Join fact to dimension via shared key (e.g. customer_id)
                pk_or_fk = f"{dim_tbl.split('.')[-1].rstrip('s')}_id"
                join_clause = f" JOIN {dim_tbl} ON {tbl_fqn}.{pk_or_fk} = {dim_tbl}.{pk_or_fk}"

            cte_sql = (
                f"{cte_name} AS (\n"
                f"  SELECT {group_by_col} AS {dim_short}, {cm.expanded_formula_sql} AS {m_id}\n"
                f"  FROM {tbl_fqn}{join_clause}{where_clause}\n"
                f"  GROUP BY {group_by_col}\n"
                f")"
            )
            ctes.append(cte_sql)

        base_cte = cte_names[0]
        select_cols = [f"{base_cte}.{dim_short}"] + [
            f"COALESCE({cn}.{m_id}, 0) AS {m_id}"
            for cn, m_id in zip(cte_names, measure_ids)
        ]
        joins = " ".join(
            f"LEFT JOIN {cn} ON {base_cte}.{dim_short} = {cn}.{dim_short}"
            for cn in cte_names[1:]
        )
        full_sql = (
            f"WITH {', '.join(ctes)}\n"
            f"SELECT {', '.join(select_cols)}\n"
            f"FROM {base_cte} {joins}\n"
            f"ORDER BY {base_cte}.{dim_short}\n"
            f"LIMIT 1000"
        )
        return full_sql, tuple(cte_names)

    def execute(
        self,
        ctx: TenantContext,
        bundle: CubeCompiledBundle,
        measure_ids: list[str],
        group_by_col: str,
        layer2: Layer2SemanticSpec,
        compiled_l3: CompiledSemanticArtifact,
        execute_sql_fn: Optional[Callable[[str], list[dict[str, Any]]]] = None,
        isolation_mode: str = "pooled_shared_db",
    ) -> CubeExecutionResult:
        if bundle.tenant_id != ctx.tenant_id:
            raise PermissionError("Cross-tenant Cube bundle access denied.")

        sql, cte_names = self.build_symmetric_aggregate_sql(
            ctx=ctx,
            measure_ids=measure_ids,
            group_by_col=group_by_col,
            layer2=layer2,
            compiled_l3=compiled_l3,
            isolation_mode=isolation_mode,
        )
        sec_ctx = {"tenant_id": ctx.tenant_id, "app_id": f"MERIDIAN_{ctx.tenant_id}"}

        if self._transport_fn is not None:
            rows = self._transport_fn(sql, sec_ctx)
        elif execute_sql_fn is not None:
            rows = execute_sql_fn(sql)
        else:
            rows = []

        return CubeExecutionResult(
            serving_mode="cube_adapter",
            tenant_id=ctx.tenant_id,
            sql_executed=sql,
            security_context=sec_ctx,
            symmetric_aggregate_ctes=cte_names,
            rows=rows,
        )
