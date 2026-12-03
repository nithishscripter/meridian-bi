"""Tenant-Isolated Authoring, Governance & Feedback Orchestration Service (M-H6).

Coordinates all hardened Meridian BI subsystems under strict ``TenantContext`` isolation:
  - Layer 1 schema sync (DDL or live Schema IR) + ``RelationDiscoveryEngine`` respecting
    permanent ``RejectedRelationConstraint``s and preserving ``MANUAL`` approvals.
  - Layer 1 -> Layer 2 drift detection (``detect_mdl_drift``) + 1-click drift repair +
    automatic ``schema_drift_repair`` Improvement Card generation.
  - Relationship approval (weight ``0.10``), rejection (permanent negative constraint),
    and role-alias / cardinality editing via ``FeedbackEngine.relations``.
  - Zero-YAML Composable MDL CRUD (entities, segments, dimensions, metrics, PII policies,
    fiscal calendar) with pure Layer 3 recompilation & 4-channel re-indexing.
  - Live 10-row Preview (``LivePreviewEngine``) with PII masking & parameterized AST RLS.
  - Conversational Query execution (``HardenedQueryPipeline``) + 1-click Chat-to-MDL &
    Channel 4 Golden SQL promotion (``FeedbackEngine.chat_extractor``).
  - Self-Reinforcing Improvement Cards inbox (accept/dismiss with automated actions).
  - Hardened Cube Core YAML bundle export (``HardenedCubeCoreCompiler``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Sequence

from meridian_bi.authoring_api.preview import ExecuteSQLFn, LivePreviewEngine, PreviewResult
from meridian_bi.context_engine.cube_adapter import CompiledCubeBundle, HardenedCubeCoreCompiler
from meridian_bi.context_engine.pipeline import HardenedQueryPipeline, PipelineQueryResponse
from meridian_bi.engine.ddl_parser import MultiDialectDDLParser
from meridian_bi.engine.dialects import DialectRegistry
from meridian_bi.feedback_engine import (
    ExtractedMDLPromotion,
    FeedbackEngine,
    FeedbackEvent,
    FeedbackEventType,
    FeedbackTargetKind,
    ImprovementCard,
    InMemoryFeedbackStore,
    new_id,
)
from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph
from meridian_bi.models.registry import (
    DeterministicHashEmbeddingProvider,
    EmbeddingProvider,
    ModelCapabilityProfile,
    ModelProfileResolver,
)
from meridian_bi.relation_engine.discovery import (
    RelationDiscoveryEngine,
    ensure_canonical_ir,
)
from meridian_bi.runtime.llm_gateway import LLMGateway
from meridian_bi.schema_ir.models import (
    CanonicalSchemaIR,
    DriftReport,
    EdgeSource,
    GovernanceState,
    RelationshipEdge,
)
from meridian_bi.security.isolation import TenantContext, TenantScopedCache
from meridian_bi.semantic_layer.compiler import (
    CompiledLayer3Artifact,
    ComposableMDLCompiler,
    detect_mdl_drift,
)
from meridian_bi.semantic_layer.hybrid_retrieval import FourChannelHybridRetriever
from meridian_bi.semantic_layer.models import (
    ComposableMDL,
    DimensionSpec,
    EntitySpec,
    FiscalCalendarModel,
    MetricSpec,
    PIIPolicyModel,
    SegmentSpec,
)


@dataclass
class TenantWorkspace:
    """Per-tenant state container strictly partitioned by ``tenant_id``."""

    tenant_id: str
    dialect: str
    schema_ir: CanonicalSchemaIR
    edges: list[RelationshipEdge]
    graph: SteinerJoinGraph
    mdl: ComposableMDL
    compiled: CompiledLayer3Artifact
    isolation_mode: Literal["pooled_shared_db", "dedicated_db"] = "pooled_shared_db"
    execute_sql_fn: ExecuteSQLFn | None = None
    last_drift_report: DriftReport | None = None
    recent_queries: dict[str, PipelineQueryResponse] = field(default_factory=dict)
    recent_questions: dict[str, str] = field(default_factory=dict)


class AuthoringService:
    """Modular, tenant-isolated authoring & runtime governance service."""

    def __init__(
        self,
        *,
        feedback: FeedbackEngine | None = None,
        retriever: FourChannelHybridRetriever | None = None,
        cache: TenantScopedCache | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        model_resolver: ModelProfileResolver | None = None,
        llm_gateway: LLMGateway | None = None,
    ) -> None:
        self.feedback = feedback or FeedbackEngine(InMemoryFeedbackStore())
        self.retriever = retriever or FourChannelHybridRetriever()
        self.cache = cache or TenantScopedCache()
        self.embedding_provider = embedding_provider or DeterministicHashEmbeddingProvider(
            model_id="BAAI/bge-m3", dimensions=1024
        )
        self.model_resolver = model_resolver or ModelProfileResolver()
        self.llm_gateway = llm_gateway
        self.discovery = RelationDiscoveryEngine()
        self.compiler = ComposableMDLCompiler()
        self.preview_engine = LivePreviewEngine(default_max_rows=10)
        self.cube_compiler = HardenedCubeCoreCompiler()
        self._workspaces: dict[str, TenantWorkspace] = {}

    def _get_ws(self, ctx: TenantContext) -> TenantWorkspace:
        ws = self._workspaces.get(ctx.tenant_id)
        if ws is None:
            raise KeyError(f"No workspace registered for tenant '{ctx.tenant_id}'.")
        return ws

    def _rebuild_and_reindex(self, ctx: TenantContext, ws: TenantWorkspace) -> None:
        ws.graph = SteinerJoinGraph.from_schema_and_edges(ws.schema_ir, ws.edges)
        ws.compiled = self.compiler.compile(ws.schema_ir, ws.graph, ws.mdl)
        self.retriever.index_compiled_artifact(
            ctx,
            ws.compiled,
            schema_ir=ws.schema_ir,
            provider=self.embedding_provider,
        )

    # ------------------------------------------------------------------
    # 1. Schema Ingestion, Incremental Drift Sync & Drift Repair
    # ------------------------------------------------------------------
    def sync_schema_ddl(
        self,
        ctx: TenantContext,
        *,
        ddl_sql: str,
        dialect: str = "postgres",
        connection_id: str = "default",
        isolation_mode: Literal["pooled_shared_db", "dedicated_db"] = "pooled_shared_db",
        execute_sql_fn: ExecuteSQLFn | None = None,
    ) -> dict[str, Any]:
        canonical_dialect = DialectRegistry.get(dialect).canonical_name
        legacy_ir = MultiDialectDDLParser().parse(
            ddl_sql,
            tenant_id=ctx.tenant_id,
            dialect=canonical_dialect,
        )
        new_ir = ensure_canonical_ir(legacy_ir)
        return self.sync_schema_ir(
            ctx,
            new_ir=new_ir,
            dialect=canonical_dialect,
            isolation_mode=isolation_mode,
            execute_sql_fn=execute_sql_fn,
        )

    def sync_schema_ir(
        self,
        ctx: TenantContext,
        *,
        new_ir: CanonicalSchemaIR | Any,
        dialect: str = "postgres",
        isolation_mode: Literal["pooled_shared_db", "dedicated_db"] = "pooled_shared_db",
        execute_sql_fn: ExecuteSQLFn | None = None,
        initial_mdl: ComposableMDL | None = None,
    ) -> dict[str, Any]:
        canonical_ir = ensure_canonical_ir(new_ir)
        canonical_dialect = DialectRegistry.get(dialect).canonical_name
        existing = self._workspaces.get(ctx.tenant_id)

        # Load persisted negative constraints so rejected edges NEVER reappear!
        rejected = self.feedback.store.list_rejected_constraints(ctx)
        disc = self.discovery.discover(canonical_ir, rejected_constraints=rejected)
        merged_edges: list[RelationshipEdge] = list(disc.active_edges) + list(disc.pending_edges)

        # Preserve prior MANUAL-approved edges if their referenced tables/columns still exist
        if existing is not None:
            existing_sigs = {e.canonical_signature() for e in merged_edges}
            rejected_sigs = {r.canonical_signature for r in rejected}
            for old_edge in existing.edges:
                if (
                    old_edge.source != EdgeSource.MANUAL
                    or old_edge.governance_state != GovernanceState.ACTIVE
                ):
                    continue
                sig = old_edge.canonical_signature()
                if sig in rejected_sigs:
                    continue
                src_t = canonical_ir.tables.get(old_edge.source_table)
                dst_t = canonical_ir.tables.get(old_edge.target_table)
                if src_t is None or dst_t is None:
                    continue
                cols_ok = all(
                    jp.src_col in src_t.columns and jp.dst_col in dst_t.columns
                    for jp in old_edge.join_pairs
                )
                if not cols_ok:
                    continue
                if sig in existing_sigs:
                    merged_edges = [
                        old_edge if e.canonical_signature() == sig else e for e in merged_edges
                    ]
                else:
                    merged_edges.append(old_edge)
                    existing_sigs.add(sig)

        mdl = existing.mdl if existing is not None else (
            initial_mdl or ComposableMDL(tenant_id=ctx.tenant_id)
        )
        graph = SteinerJoinGraph.from_schema_and_edges(canonical_ir, merged_edges)

        drift_report: DriftReport | None = None
        if existing is not None:
            drift_report = detect_mdl_drift(existing.schema_ir, canonical_ir, mdl, merged_edges)
            self._emit_drift_improvement_cards(ctx, drift_report)

        ws = TenantWorkspace(
            tenant_id=ctx.tenant_id,
            dialect=canonical_dialect,
            schema_ir=canonical_ir,
            edges=merged_edges,
            graph=graph,
            mdl=mdl,
            compiled=self.compiler.compile(canonical_ir, graph, mdl),
            isolation_mode=isolation_mode,
            execute_sql_fn=execute_sql_fn if execute_sql_fn is not None else (
                existing.execute_sql_fn if existing is not None else None
            ),
            last_drift_report=drift_report,
            recent_queries=dict(existing.recent_queries) if existing is not None else {},
            recent_questions=dict(existing.recent_questions) if existing is not None else {},
        )
        self._workspaces[ctx.tenant_id] = ws
        self._rebuild_and_reindex(ctx, ws)

        return {
            "tenant_id": ctx.tenant_id,
            "dialect": canonical_dialect,
            "table_count": len(canonical_ir.tables),
            "active_edge_count": len(
                [e for e in merged_edges if e.governance_state == GovernanceState.ACTIVE]
            ),
            "pending_edge_count": len(
                [e for e in merged_edges if e.governance_state == GovernanceState.PENDING_REVIEW]
            ),
            "suppressed_edge_count": len(disc.suppressed_edges),
            "drift_flagged_ids": list(ws.compiled.drift_flagged_ids),
            "drift_report": drift_report.model_dump() if drift_report is not None else None,
        }

    def _emit_drift_improvement_cards(self, ctx: TenantContext, report: DriftReport) -> None:
        if not report.impacted_semantics:
            return
        import re as _re

        rename_pair_re = _re.compile(r"([A-Za-z0-9_.-]+)\s*->\s*([A-Za-z0-9_.-]+)")
        for impact in report.impacted_semantics:
            missing_cols = [
                r.split(":", 1)[1] for r in impact.missing_refs if r.startswith("column:")
            ]
            missing_ref = missing_cols[0] if missing_cols else (
                impact.missing_refs[0] if impact.missing_refs else ""
            )
            rename_map = {m.group(1): m.group(2) for m in rename_pair_re.finditer(impact.reason)}
            suggested = rename_map.get(missing_ref)
            if suggested is None and missing_ref and "." in missing_ref:
                tbl_prefix = missing_ref.rsplit(".", 1)[0] + "."
                same_tbl_added = [c for c in report.added_columns if c.startswith(tbl_prefix)]
                if len(same_tbl_added) == 1:
                    suggested = same_tbl_added[0]

            card = ImprovementCard(
                card_id=new_id("card"),
                tenant_id=ctx.tenant_id,
                card_kind="schema_drift_repair",
                title=f"Schema drift broke {impact.object_kind} '{impact.object_id}'",
                description=(
                    f"{impact.reason}"
                    + (f" Suggested replacement: {suggested}." if suggested else "")
                ),
                suggested_action={
                    "object_kind": impact.object_kind,
                    "object_id": impact.object_id,
                    "missing_column_ref": missing_ref,
                    "suggested_replacement": suggested,
                    "all_suggestions": [suggested] if suggested else [],
                },
                occurrence_count=1,
            )
            dedupe_key = f"drift:{impact.object_kind}:{impact.object_id}:{missing_ref}"
            self.feedback.store.upsert_improvement_card(ctx, dedupe_key, card)

    def get_drift_report(self, ctx: TenantContext) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        return {
            "tenant_id": ctx.tenant_id,
            "drift_flagged_ids": list(ws.compiled.drift_flagged_ids),
            "last_drift_report": (
                ws.last_drift_report.model_dump() if ws.last_drift_report is not None else None
            ),
            "details": {
                mid: list(cm.drift_reasons)
                for mid, cm in ws.compiled.metrics.items()
                if cm.status == "needs_review_drift"
            },
        }

    def repair_drifted_binding(
        self,
        ctx: TenantContext,
        *,
        object_kind: Literal["entity", "segment", "dimension", "metric", "golden_sql"],
        object_id: str,
        old_column_ref: str,
        new_column_ref: str,
        actor_id: str = "analyst",
    ) -> dict[str, Any]:
        """1-click schema drift repair: rebinds a renamed column in Layer 2 and recompiles."""
        ws = self._get_ws(ctx)
        old_col = old_column_ref.split(".")[-1]
        new_col = new_column_ref.split(".")[-1]

        def _swap_sql(sql: str) -> str:
            out = sql.replace(old_column_ref, new_column_ref)
            if out == sql and f".{old_col}" in sql:
                out = sql.replace(f".{old_col}", f".{new_col}")
            return out

        def _swap_refs(refs: list[str]) -> list[str]:
            return [new_column_ref if r == old_column_ref else r for r in refs]

        if object_kind == "metric" and object_id in ws.mdl.metrics:
            m = ws.mdl.metrics[object_id]
            ws.mdl.metrics[object_id] = MetricSpec(
                metric_id=m.metric_id,
                display_name=m.display_name,
                entity_id=m.entity_id,
                expression_sql=_swap_sql(m.expression_sql),
                column_refs=_swap_refs(list(m.column_refs)),
                composed_from=list(m.composed_from),
                base_segments=list(m.base_segments),
                join_pins=list(m.join_pins),
                default_time_column=m.default_time_column,
                aggregation_kind=m.aggregation_kind,
                description=m.description,
                synonyms=list(m.synonyms),
                drift_status="valid",
            )
        elif object_kind == "segment" and object_id in ws.mdl.segments:
            s = ws.mdl.segments[object_id]
            ws.mdl.segments[object_id] = SegmentSpec(
                segment_id=s.segment_id,
                display_name=s.display_name,
                entity_id=s.entity_id,
                filter_sql=_swap_sql(s.filter_sql),
                column_refs=_swap_refs(list(s.column_refs)),
                join_pins=list(s.join_pins),
                description=s.description,
                synonyms=list(s.synonyms),
                drift_status="valid",
            )
        elif object_kind == "dimension" and object_id in ws.mdl.dimensions:
            d = ws.mdl.dimensions[object_id]
            ws.mdl.dimensions[object_id] = DimensionSpec(
                dimension_id=d.dimension_id,
                display_name=d.display_name,
                entity_id=d.entity_id,
                expression_sql=_swap_sql(d.expression_sql),
                column_refs=_swap_refs(list(d.column_refs)),
                join_pins=list(d.join_pins),
                data_type=d.data_type,
                description=d.description,
                synonyms=list(d.synonyms),
                drift_status="valid",
            )
        elif object_kind == "entity" and object_id in ws.mdl.entities:
            e = ws.mdl.entities[object_id]
            new_pks = [new_col if c == old_col else c for c in e.primary_key_cols]
            new_tc = (
                new_col
                if e.default_time_column in (old_col, old_column_ref)
                else e.default_time_column
            )
            ws.mdl.entities[object_id] = EntitySpec(
                entity_id=e.entity_id,
                display_name=e.display_name,
                base_table=e.base_table,
                primary_key_cols=new_pks,
                description=e.description,
                synonyms=list(e.synonyms),
                default_time_column=new_tc,
                drift_status="valid",
            )
        elif object_kind == "golden_sql" and object_id in ws.mdl.golden_sqls:
            g = ws.mdl.golden_sqls[object_id]
            from meridian_bi.semantic_layer.models import GoldenSQLSpec

            ws.mdl.golden_sqls[object_id] = GoldenSQLSpec(
                golden_id=g.golden_id,
                question=g.question,
                sql=_swap_sql(g.sql),
                dialect=g.dialect,
                tables_used=list(g.tables_used),
                column_refs=_swap_refs(list(g.column_refs)),
                join_pins=list(g.join_pins),
                verified_by=actor_id,
                drift_status="valid",
            )
        else:
            raise KeyError(f"Semantic object {object_kind}:{object_id} not found.")

        ws.mdl.mdl_version += 1
        self._rebuild_and_reindex(ctx, ws)

        kind_map = {
            "metric": FeedbackTargetKind.METRIC,
            "segment": FeedbackTargetKind.SEGMENT,
            "dimension": FeedbackTargetKind.DIMENSION,
            "golden_sql": FeedbackTargetKind.GOLDEN_SQL,
            "entity": FeedbackTargetKind.METRIC,
        }
        self.feedback.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.DRIFT_RESOLVED,
                target_kind=kind_map[object_kind],
                target_id=object_id,
                payload={"old_column_ref": old_column_ref, "new_column_ref": new_column_ref},
            ),
        )

        # Mark matching drift cards accepted
        for card in self.feedback.store.list_improvement_cards(ctx, status="open"):
            if (
                card.card_kind == "schema_drift_repair"
                and card.suggested_action.get("object_id") == object_id
            ):
                self.feedback.store.update_improvement_card_status(ctx, card.card_id, "accepted")

        return {
            "repaired": True,
            "object_kind": object_kind,
            "object_id": object_id,
            "mdl_version": ws.mdl.mdl_version,
            "drift_flagged_ids": list(ws.compiled.drift_flagged_ids),
        }

    # ------------------------------------------------------------------
    # 2. Relationship Edge Review Queue (Approve / Reject / Edit)
    # ------------------------------------------------------------------
    def list_relationships(self, ctx: TenantContext) -> list[dict[str, Any]]:
        ws = self._get_ws(ctx)
        return [e.model_dump() for e in ws.edges]

    def _find_edge_idx(self, ws: TenantWorkspace, edge_id: str) -> int:
        for i, e in enumerate(ws.edges):
            if e.edge_id == edge_id or e.edge_name == edge_id:
                return i
        raise KeyError(f"Relationship edge '{edge_id}' not found.")

    def approve_relationship(
        self, ctx: TenantContext, edge_id: str, *, actor_id: str = "analyst"
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        idx = self._find_edge_idx(ws, edge_id)
        approved = self.feedback.relations.approve_edge(ctx, ws.edges[idx], actor_id=actor_id)
        ws.edges[idx] = approved
        self._rebuild_and_reindex(ctx, ws)
        return approved.model_dump()

    def reject_relationship(
        self,
        ctx: TenantContext,
        edge_id: str,
        *,
        actor_id: str = "analyst",
        reason: str = "",
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        idx = self._find_edge_idx(ws, edge_id)
        rejected_edge, constraint = self.feedback.relations.reject_edge(
            ctx, ws.edges[idx], actor_id=actor_id, reason=reason
        )
        ws.edges[idx] = rejected_edge
        self._rebuild_and_reindex(ctx, ws)
        return {
            "edge": rejected_edge.model_dump(),
            "constraint": constraint.model_dump(),
        }

    def edit_relationship(
        self,
        ctx: TenantContext,
        edge_id: str,
        *,
        role_alias: str | None = None,
        cardinality: str | None = None,
        actor_id: str = "analyst",
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        idx = self._find_edge_idx(ws, edge_id)
        old = ws.edges[idx]
        data = old.model_dump()
        if role_alias is not None:
            data["role_alias"] = role_alias
            data["edge_name"] = f"{old.source_table.split('.')[-1]}_to_{role_alias}"
        if cardinality is not None:
            data["cardinality"] = cardinality
        data["source"] = EdgeSource.MANUAL
        data["approved_by"] = actor_id
        data["approved_at"] = datetime.now(timezone.utc)
        updated = RelationshipEdge(**data)
        ws.edges[idx] = updated
        self.feedback.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.RELATION_EDITED,
                target_kind=FeedbackTargetKind.RELATIONSHIP_EDGE,
                target_id=updated.edge_id,
                payload={"role_alias": role_alias, "cardinality": cardinality},
            ),
        )
        self._rebuild_and_reindex(ctx, ws)
        return updated.model_dump()

    # ------------------------------------------------------------------
    # 3. Zero-YAML Composable MDL CRUD + Live 10-Row Preview
    # ------------------------------------------------------------------
    def upsert_entity(self, ctx: TenantContext, spec: EntitySpec | dict[str, Any]) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        obj = spec if isinstance(spec, EntitySpec) else EntitySpec(**spec)
        ws.mdl.entities[obj.entity_id] = obj
        ws.mdl.mdl_version += 1
        self._rebuild_and_reindex(ctx, ws)
        return {"entity_id": obj.entity_id, "mdl_version": ws.mdl.mdl_version}

    def upsert_segment(self, ctx: TenantContext, spec: SegmentSpec | dict[str, Any]) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        obj = spec if isinstance(spec, SegmentSpec) else SegmentSpec(**spec)
        ws.mdl.segments[obj.segment_id] = obj
        ws.mdl.mdl_version += 1
        self._rebuild_and_reindex(ctx, ws)
        cs = ws.compiled.segments[obj.segment_id]
        return {
            "segment_id": cs.segment_id,
            "status": cs.status,
            "drift_reasons": list(cs.drift_reasons),
            "mdl_version": ws.mdl.mdl_version,
        }

    def upsert_dimension(
        self, ctx: TenantContext, spec: DimensionSpec | dict[str, Any]
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        obj = spec if isinstance(spec, DimensionSpec) else DimensionSpec(**spec)
        ws.mdl.dimensions[obj.dimension_id] = obj
        ws.mdl.mdl_version += 1
        self._rebuild_and_reindex(ctx, ws)
        cd = ws.compiled.dimensions[obj.dimension_id]
        return {
            "dimension_id": cd.dimension_id,
            "status": cd.status,
            "drift_reasons": list(cd.drift_reasons),
            "mdl_version": ws.mdl.mdl_version,
        }

    def upsert_metric(self, ctx: TenantContext, spec: MetricSpec | dict[str, Any]) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        obj = spec if isinstance(spec, MetricSpec) else MetricSpec(**spec)
        ws.mdl.metrics[obj.metric_id] = obj
        ws.mdl.mdl_version += 1
        self._rebuild_and_reindex(ctx, ws)
        cm = ws.compiled.metrics[obj.metric_id]
        return {
            "metric_id": cm.metric_id,
            "status": cm.status,
            "expanded_formula_sql": cm.expanded_formula_sql,
            "required_filters_sql": list(cm.required_filters_sql),
            "drift_reasons": list(cm.drift_reasons),
            "mdl_version": ws.mdl.mdl_version,
        }

    def upsert_pii_policy(
        self, ctx: TenantContext, policy: PIIPolicyModel | dict[str, Any]
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        obj = policy if isinstance(policy, PIIPolicyModel) else PIIPolicyModel(**policy)
        ws.mdl.pii_policies = [
            p for p in ws.mdl.pii_policies if p.column_ref.lower() != obj.column_ref.lower()
        ]
        ws.mdl.pii_policies.append(obj)
        ws.mdl.mdl_version += 1
        self._rebuild_and_reindex(ctx, ws)
        return obj.model_dump()

    def update_fiscal_calendar(
        self, ctx: TenantContext, calendar_spec: FiscalCalendarModel | dict[str, Any]
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        obj = (
            calendar_spec
            if isinstance(calendar_spec, FiscalCalendarModel)
            else FiscalCalendarModel(**calendar_spec)
        )
        ws.mdl.fiscal_calendar = obj
        ws.mdl.mdl_version += 1
        self._rebuild_and_reindex(ctx, ws)
        return obj.model_dump()

    def preview_semantic_object(
        self,
        ctx: TenantContext,
        *,
        kind: Literal["metric", "segment", "dimension"],
        spec: dict[str, Any] | MetricSpec | SegmentSpec | DimensionSpec,
        group_by_dimension_ids: Sequence[str] = (),
        segment_ids: Sequence[str] = (),
        max_rows: int = 10,
    ) -> PreviewResult:
        ws = self._get_ws(ctx)
        if kind == "metric":
            obj = spec if isinstance(spec, MetricSpec) else MetricSpec(**spec)
            return self.preview_engine.preview_metric(
                ctx,
                metric=obj,
                schema_ir=ws.schema_ir,
                graph=ws.graph,
                mdl=ws.mdl,
                dialect=ws.dialect,
                isolation_mode=ws.isolation_mode,
                group_by_dimension_ids=group_by_dimension_ids,
                segment_ids=segment_ids,
                max_rows=max_rows,
                execute_sql_fn=ws.execute_sql_fn,
            )
        if kind == "segment":
            obj = spec if isinstance(spec, SegmentSpec) else SegmentSpec(**spec)
            return self.preview_engine.preview_segment(
                ctx,
                segment=obj,
                schema_ir=ws.schema_ir,
                graph=ws.graph,
                mdl=ws.mdl,
                dialect=ws.dialect,
                isolation_mode=ws.isolation_mode,
                max_rows=max_rows,
                execute_sql_fn=ws.execute_sql_fn,
            )
        obj = spec if isinstance(spec, DimensionSpec) else DimensionSpec(**spec)
        return self.preview_engine.preview_dimension(
            ctx,
            dimension=obj,
            schema_ir=ws.schema_ir,
            graph=ws.graph,
            mdl=ws.mdl,
            dialect=ws.dialect,
            isolation_mode=ws.isolation_mode,
            max_rows=max_rows,
            execute_sql_fn=ws.execute_sql_fn,
        )

    def get_mdl_summary(self, ctx: TenantContext) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        return {
            "tenant_id": ctx.tenant_id,
            "mdl_version": ws.mdl.mdl_version,
            "dialect": ws.dialect,
            "serving_mode": ws.mdl.serving_mode,
            "fiscal_calendar": ws.mdl.fiscal_calendar.model_dump(),
            "entities": {k: v.model_dump() for k, v in ws.mdl.entities.items()},
            "segments": {k: v.model_dump() for k, v in ws.mdl.segments.items()},
            "dimensions": {k: v.model_dump() for k, v in ws.mdl.dimensions.items()},
            "metrics": {k: v.model_dump() for k, v in ws.mdl.metrics.items()},
            "golden_sqls": {k: v.model_dump() for k, v in ws.mdl.golden_sqls.items()},
            "pii_policies": [p.model_dump() for p in ws.mdl.pii_policies],
            "drift_flagged_ids": list(ws.compiled.drift_flagged_ids),
        }

    # ------------------------------------------------------------------
    # 4. Conversational Query & 1-Click Chat-to-MDL Promotion
    # ------------------------------------------------------------------
    def run_query(
        self,
        ctx: TenantContext,
        *,
        question: str,
        session_id: str = "default",
        model_id: str = "google/gemma-4-26B-A4B-it",
        provider: str = "vllm",
        user_selections: dict[str, str] | None = None,
        actor_id: str = "analyst",
        llm_gateway: LLMGateway | None = None,
        now_utc: datetime | None = None,
    ) -> PipelineQueryResponse:
        ws = self._get_ws(ctx)
        gw = llm_gateway or self.llm_gateway
        if gw is None:
            raise ValueError("No LLMGateway configured for AuthoringService.run_query.")
        if ws.execute_sql_fn is None:
            raise ValueError("No read-only execute_sql_fn attached for tenant workspace.")
        profile: ModelCapabilityProfile = self.model_resolver.resolve(
            model_id=model_id, provider=provider
        )
        pipeline = HardenedQueryPipeline(
            retriever=self.retriever,
            llm_gateway=gw,
            feedback_engine=self.feedback,
            cache=self.cache,
        )
        resp = pipeline.run(
            ctx,
            question=question,
            session_id=session_id,
            dialect=ws.dialect,
            schema_ir=ws.schema_ir,
            graph=ws.graph,
            mdl=ws.mdl,
            compiled_artifact=ws.compiled,
            execute_fn=ws.execute_sql_fn,
            embedding_provider=self.embedding_provider,
            model_profile=profile,
            user_selections=user_selections,
            enforce_rls=(ws.isolation_mode == "pooled_shared_db"),
            now_utc=now_utc,
            actor_id=actor_id,
        )
        ws.recent_queries[resp.query_id] = resp
        ws.recent_questions[resp.query_id] = question
        return resp

    def promote_query_to_mdl(
        self,
        ctx: TenantContext,
        *,
        query_id: str | None = None,
        verified_sql: str | None = None,
        question: str | None = None,
        metric_id: str | None = None,
        display_name: str,
        entity_id: str | None = None,
        actor_id: str = "analyst",
        synonyms: Sequence[str] = (),
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        sql_to_promote = verified_sql
        q_text = question
        if query_id is not None:
            prev = ws.recent_queries.get(query_id)
            if prev is None:
                raise KeyError(f"Query '{query_id}' not found for tenant '{ctx.tenant_id}'.")
            sql_to_promote = sql_to_promote or prev.sql
            q_text = q_text or ws.recent_questions.get(query_id, display_name)
        if not sql_to_promote:
            raise ValueError("Either verified_sql or a completed query_id with sql is required.")

        derived_mid = metric_id or (
            "".join(ch if ch.isalnum() else "_" for ch in display_name.lower()).strip("_")
            or new_id("metric")
        )
        promo: ExtractedMDLPromotion = self.feedback.chat_extractor.extract(
            name=display_name,
            metric_id=derived_mid,
            question=q_text or display_name,
            verified_sql=sql_to_promote,
            dialect=ws.dialect,
            schema_ir=ws.schema_ir,
            graph=ws.graph,
            base_entity=entity_id,
            promoted_from_query_id=query_id,
            synonyms=synonyms,
        )
        self.feedback.chat_extractor.promote_into_mdl(
            ctx, ws.mdl, promo, store=self.feedback.store, actor_id=actor_id
        )
        self._rebuild_and_reindex(ctx, ws)
        cm = ws.compiled.metrics.get(promo.metric.metric_id)
        seg_sql = promo.segment.filter_sql if promo.segment else ""
        rls_stripped = "tenant_id" in sql_to_promote.lower() and "tenant_id" not in seg_sql.lower()
        return {
            "metric_id": promo.metric.metric_id,
            "segment_id": promo.segment.segment_id if promo.segment else None,
            "golden_id": promo.golden_sql.golden_id,
            "join_pins": list(promo.extracted_join_pins),
            "column_refs": list(promo.metric.column_refs),
            "rls_stripped": rls_stripped,
            "status": cm.status if cm else "unknown",
            "mdl_version": ws.mdl.mdl_version,
        }

    # ------------------------------------------------------------------
    # 5. Self-Reinforcing Improvement Cards Inbox
    # ------------------------------------------------------------------
    def list_improvement_cards(
        self, ctx: TenantContext, *, status: str | None = None
    ) -> list[dict[str, Any]]:
        cards = self.feedback.store.list_improvement_cards(ctx, status=status)
        return [c.model_dump() for c in cards]

    def resolve_improvement_card(
        self,
        ctx: TenantContext,
        card_id: str,
        *,
        action: Literal["accept", "dismiss"],
        actor_id: str = "analyst",
    ) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        cards = self.feedback.store.list_improvement_cards(ctx)
        target = next((c for c in cards if c.card_id == card_id), None)
        if target is None:
            raise KeyError(f"Improvement card '{card_id}' not found.")

        new_status = "accepted" if action == "accept" else "dismissed"
        applied_effect: dict[str, Any] = {}

        if action == "accept":
            sa = target.suggested_action
            if target.card_kind == "default_join_pin_suggestion":
                amb_key = str(sa.get("ambiguity_key", ""))
                chosen = str(sa.get("chosen_option_id", ""))
                if amb_key and chosen:
                    stat = self.feedback.ambiguity.promote_default(
                        ctx, ambiguity_key=amb_key, chosen_option_id=chosen, actor_id=actor_id
                    )
                    applied_effect = {"promoted_default": stat.model_dump() if stat else None}
            elif target.card_kind == "schema_drift_repair":
                sugg = sa.get("suggested_replacement")
                if sugg and sa.get("object_kind") and sa.get("object_id") and sa.get("missing_column_ref"):
                    applied_effect = self.repair_drifted_binding(
                        ctx,
                        object_kind=sa["object_kind"],
                        object_id=sa["object_id"],
                        old_column_ref=sa["missing_column_ref"],
                        new_column_ref=sugg,
                        actor_id=actor_id,
                    )

        updated = self.feedback.store.update_improvement_card_status(ctx, card_id, new_status)
        return {
            "card": updated.model_dump() if updated else target.model_dump(),
            "applied_effect": applied_effect,
        }

    # ------------------------------------------------------------------
    # 6. Cube Core YAML Export
    # ------------------------------------------------------------------
    def export_cube_bundle(self, ctx: TenantContext) -> dict[str, Any]:
        ws = self._get_ws(ctx)
        bundle: CompiledCubeBundle = self.cube_compiler.compile(
            ws.schema_ir, ws.graph, ws.mdl, ws.compiled
        )
        return {
            "tenant_id": ctx.tenant_id,
            "cubes_yaml": dict(bundle.cubes_yaml),
            "views_yaml": dict(bundle.views_yaml),
            "cube_js_security_config": bundle.cube_js_security_config,
        }


__all__ = [
    "TenantWorkspace",
    "AuthoringService",
]
