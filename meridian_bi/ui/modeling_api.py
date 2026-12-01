"""Tenant Modeling UI Backend Controller (M5.2).

Provides tenant-scoped endpoints/methods for:
  - 1-click relationship edge approval / disablement
  - Visual segment / metric / join-pin builder
  - Save-from-Chat promotion (`SaveFromChatExtractor`)
  - Drift review alerts
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from meridian_bi.engine.join_graph import WeightedJoinGraph
from meridian_bi.engine.schema_ir import CanonicalSchemaIR, JoinEdge
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantics.composable_mdl import (
    CompiledSemanticArtifact,
    DimensionSpec,
    EntitySpec,
    Layer2SemanticSpec,
    MetricSpec,
    SaveFromChatExtractor,
    SegmentSpec,
    SemanticCompiler,
)


@dataclass
class TenantModelingWorkspace:
    tenant_id: str
    schema_ir: CanonicalSchemaIR
    edges: list[JoinEdge]
    layer2: Layer2SemanticSpec
    compiled: CompiledSemanticArtifact


class TenantModelingController:
    """Manages per-tenant schema edges, composable semantics, and drift alerts."""

    def __init__(self) -> None:
        self._workspaces: dict[str, TenantModelingWorkspace] = {}
        self._compiler = SemanticCompiler()
        self._chat_extractor = SaveFromChatExtractor()

    def register_workspace(
        self,
        ctx: TenantContext,
        schema_ir: CanonicalSchemaIR,
        edges: list[JoinEdge],
        layer2: Optional[Layer2SemanticSpec] = None,
    ) -> TenantModelingWorkspace:
        l2 = layer2 or Layer2SemanticSpec(tenant_id=ctx.tenant_id)
        graph = WeightedJoinGraph.from_schema_and_edges(schema_ir, edges)
        compiled = self._compiler.compile(schema_ir, graph, l2)
        ws = TenantModelingWorkspace(
            tenant_id=ctx.tenant_id,
            schema_ir=schema_ir,
            edges=list(edges),
            layer2=l2,
            compiled=compiled,
        )
        self._workspaces[ctx.tenant_id] = ws
        return ws

    def _get_ws(self, ctx: TenantContext) -> TenantModelingWorkspace:
        ws = self._workspaces.get(ctx.tenant_id)
        if ws is None:
            raise KeyError(f"No modeling workspace registered for tenant '{ctx.tenant_id}'.")
        return ws

    def list_relationships(self, ctx: TenantContext) -> list[dict[str, Any]]:
        ws = self._get_ws(ctx)
        return [e.to_dict() for e in ws.edges]

    def set_edge_status(
        self, ctx: TenantContext, edge_id: str, status: str
    ) -> dict[str, Any]:
        if status not in ("active", "pending_review", "disabled", "rejected"):
            raise ValueError(f"Invalid edge status: '{status}'")
        ws = self._get_ws(ctx)
        for edge in ws.edges:
            if edge.edge_id == edge_id or edge.edge_name == edge_id:
                edge.status = status  # type: ignore[assignment]
                self._recompile(ws)
                return edge.to_dict()
        raise KeyError(f"Edge '{edge_id}' not found.")

    def upsert_metric(
        self,
        ctx: TenantContext,
        metric_id: str,
        name: str,
        entity_id: str,
        formula_sql: str,
        column_refs: tuple[str, ...],
        base_segments: tuple[str, ...] = (),
        join_pins: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        ws.layer2.metrics[metric_id] = MetricSpec(
            metric_id=metric_id,
            name=name,
            entity_id=entity_id,
            formula_sql=formula_sql,
            base_segments=base_segments,
            column_refs=column_refs,
            join_pins=join_pins,
        )
        self._recompile(ws)
        cm = ws.compiled.metrics[metric_id]
        return {
            "metric_id": cm.metric_id,
            "status": cm.status,
            "expanded_formula_sql": cm.expanded_formula_sql,
            "drift_reasons": list(cm.drift_reasons),
        }

    def promote_from_chat(
        self,
        ctx: TenantContext,
        metric_id: str,
        display_name: str,
        verified_sql: str,
        entity_id: str,
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        graph = WeightedJoinGraph.from_schema_and_edges(ws.schema_ir, ws.edges)
        metric, segment = self._chat_extractor.extract_metric_from_sql(
            name=display_name,
            sql=verified_sql,
            ir=ws.schema_ir,
            graph=graph,
        )
        if segment is not None:
            ws.layer2.segments[segment.segment_id] = segment
        ws.layer2.metrics[metric.metric_id] = metric
        self._recompile(ws)
        return {
            "metric_id": metric.metric_id,
            "join_pins": list(metric.join_pins),
            "column_refs": list(metric.column_refs),
            "status": ws.compiled.metrics[metric.metric_id].status,
        }

    def get_drift_alerts(self, ctx: TenantContext) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        return {
            "tenant_id": ctx.tenant_id,
            "drift_flagged_ids": list(ws.compiled.drift_flagged_ids),
            "details": {
                k: list(v.drift_reasons)
                for k, v in ws.compiled.metrics.items()
                if v.status == "needs_review_drift"
            },
        }

    def _recompile(self, ws: TenantModelingWorkspace) -> None:
        graph = WeightedJoinGraph.from_schema_and_edges(ws.schema_ir, ws.edges)
        ws.compiled = self._compiler.compile(ws.schema_ir, graph, ws.layer2)
