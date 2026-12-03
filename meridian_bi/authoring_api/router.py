"""Modular FastAPI + Zero-Dependency Authoring API Router (M-H6).

Exposes every Meridian BI zero-YAML authoring, live 10-row preview, relationship
flywheel, drift-repair, Chat-to-MDL promotion, improvement-card, and Cube Core export
endpoint behind mandatory ``X-Tenant-ID`` UUID isolation.

When ``fastapi`` is installed, ``create_authoring_app()`` mounts all routes onto a real
``FastAPI`` application with HTTP RLS middleware. In stdlib-only environments,
``AuthoringAPIRouter.dispatch(...)`` provides an identical contract-enforced HTTP router
for zero-dependency verification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from meridian_bi._pydantic_compat import ValidationError
from meridian_bi.authoring_api.service import AuthoringService
from meridian_bi.engine.dialects import DialectRegistry
from meridian_bi.security.isolation import (
    TenantContext,
    TenantIsolationError,
    validate_tenant_id,
)

try:
    from fastapi import APIRouter, FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
except Exception:  # pragma: no cover - optional in stdlib CI
    APIRouter = None  # type: ignore[assignment]
    FastAPI = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment]
    HTMLResponse = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]


_UI_INDEX_PATH = Path(__file__).resolve().parents[1] / "ui" / "index.html"


@dataclass
class APIResponse:
    status_code: int
    body: Any
    content_type: str = "application/json"


def _get_header(headers: dict[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def _extract_tenant_context(headers: dict[str, str] | None) -> TenantContext:
    raw = _get_header(headers, "X-Tenant-ID")
    if not raw:
        raise TenantIsolationError("Missing mandatory X-Tenant-ID header.")
    return TenantContext(tenant_id=validate_tenant_id(raw))


class AuthoringAPIRouter:
    """Contract-enforced HTTP router for Meridian BI M-H6 Authoring & Feedback API."""

    _REL_APPROVE_RE = re.compile(r"^/api/v1/relationships/([^/]+)/approve$")
    _REL_REJECT_RE = re.compile(r"^/api/v1/relationships/([^/]+)/reject$")
    _REL_EDIT_RE = re.compile(r"^/api/v1/relationships/([^/]+)$")
    _QUERY_PROMOTE_RE = re.compile(r"^/api/v1/query/([^/]+)/promote$")
    _CARD_ACTION_RE = re.compile(r"^/api/v1/feedback/cards/([^/]+)/(accept|dismiss)$")

    def __init__(self, service: AuthoringService | None = None) -> None:
        self.service = service or AuthoringService()

    def dispatch(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        query_params: dict[str, str] | None = None,
    ) -> APIResponse:
        m = method.upper().strip()
        p = path.split("?", 1)[0].rstrip("/") or "/"
        payload = body or {}
        qparams = query_params or {}

        # Public health & static workbench routes
        if m == "GET" and p == "/health":
            return APIResponse(
                200,
                {"status": "ok", "supported_dialects": DialectRegistry.supported_dialects()},
            )
        if m == "GET" and p == "/api/v1/dialects":
            return APIResponse(200, {"dialects": DialectRegistry.supported_dialects()})
        if m == "GET" and p == "/ui":
            html = _UI_INDEX_PATH.read_text(encoding="utf-8") if _UI_INDEX_PATH.exists() else ""
            return APIResponse(200, html, content_type="text/html; charset=utf-8")

        # Mandatory tenant isolation check for all /api/v1/* endpoints
        try:
            ctx = _extract_tenant_context(headers)
        except TenantIsolationError as exc:
            return APIResponse(400, {"error": str(exc)})

        # Optional tenant_id body mismatch guard
        if "tenant_id" in payload and str(payload["tenant_id"]).strip():
            try:
                body_tid = validate_tenant_id(str(payload["tenant_id"]))
            except TenantIsolationError as exc:
                return APIResponse(400, {"error": str(exc)})
            if body_tid != ctx.tenant_id:
                return APIResponse(
                    403, {"error": "Payload tenant_id does not match X-Tenant-ID header."}
                )

        # Reject detached glossary structurally on any semantics endpoint
        if p.startswith("/api/v1/semantics") and "glossary" in payload:
            return APIResponse(
                422,
                {"error": "Detached 'glossary' is structurally forbidden in Meridian BI ComposableMDL."},
            )

        actor = str(_get_header(headers, "X-Actor-ID") or payload.get("actor_id") or "analyst")

        try:
            # ---- Schema sync ----
            if m == "POST" and p == "/api/v1/schema/sync":
                res = self.service.sync_schema_ddl(
                    ctx,
                    ddl_sql=str(payload.get("ddl_sql", "")),
                    dialect=str(payload.get("dialect", "postgres")),
                    connection_id=str(payload.get("connection_id", "default")),
                    isolation_mode=payload.get("isolation_mode", "pooled_shared_db"),
                )
                return APIResponse(200, res)

            # ---- Relationships ----
            if m == "GET" and p == "/api/v1/relationships":
                return APIResponse(200, {"edges": self.service.list_relationships(ctx)})

            m_app = self._REL_APPROVE_RE.match(p)
            if m == "POST" and m_app:
                edge = self.service.approve_relationship(ctx, m_app.group(1), actor_id=actor)
                return APIResponse(200, {"edge": edge})

            m_rej = self._REL_REJECT_RE.match(p)
            if m == "POST" and m_rej:
                res = self.service.reject_relationship(
                    ctx,
                    m_rej.group(1),
                    actor_id=actor,
                    reason=str(payload.get("reason", "")),
                )
                return APIResponse(200, res)

            m_edit = self._REL_EDIT_RE.match(p)
            if m == "PATCH" and m_edit:
                edge = self.service.edit_relationship(
                    ctx,
                    m_edit.group(1),
                    role_alias=payload.get("role_alias"),
                    cardinality=payload.get("cardinality"),
                    actor_id=actor,
                )
                return APIResponse(200, {"edge": edge})

            # ---- Composable MDL CRUD & Live 10-Row Preview ----
            if m == "GET" and p == "/api/v1/semantics/mdl":
                return APIResponse(200, self.service.get_mdl_summary(ctx))
            if m == "POST" and p == "/api/v1/semantics/entities":
                return APIResponse(200, self.service.upsert_entity(ctx, payload))
            if m == "POST" and p == "/api/v1/semantics/segments":
                return APIResponse(200, self.service.upsert_segment(ctx, payload))
            if m == "POST" and p == "/api/v1/semantics/dimensions":
                return APIResponse(200, self.service.upsert_dimension(ctx, payload))
            if m == "POST" and p == "/api/v1/semantics/metrics":
                return APIResponse(200, self.service.upsert_metric(ctx, payload))
            if m == "POST" and p == "/api/v1/semantics/pii-policies":
                return APIResponse(200, self.service.upsert_pii_policy(ctx, payload))
            if m == "PUT" and p == "/api/v1/semantics/fiscal-calendar":
                return APIResponse(200, self.service.update_fiscal_calendar(ctx, payload))

            if m == "POST" and p == "/api/v1/semantics/preview":
                kind = payload.get("kind")
                if kind not in ("metric", "segment", "dimension"):
                    return APIResponse(
                        422, {"error": "Preview 'kind' must be 'metric', 'segment', or 'dimension'."}
                    )
                prev = self.service.preview_semantic_object(
                    ctx,
                    kind=kind,
                    spec=dict(payload.get("spec") or {}),
                    group_by_dimension_ids=list(payload.get("group_by_dimension_ids") or ()),
                    segment_ids=list(payload.get("segment_ids") or ()),
                    max_rows=int(payload.get("max_rows", 10)),
                )
                return APIResponse(200, prev.model_dump())

            # ---- Schema Drift & 1-Click Repair ----
            if m == "GET" and p == "/api/v1/semantics/drift":
                return APIResponse(200, self.service.get_drift_report(ctx))
            if m == "POST" and p == "/api/v1/semantics/drift/repair":
                res = self.service.repair_drifted_binding(
                    ctx,
                    object_kind=payload["object_kind"],
                    object_id=payload["object_id"],
                    old_column_ref=payload["old_column_ref"],
                    new_column_ref=payload["new_column_ref"],
                    actor_id=actor,
                )
                return APIResponse(200, res)

            # ---- Conversational Query & 1-Click Chat-to-MDL Promotion ----
            if m == "POST" and p == "/api/v1/query":
                resp = self.service.run_query(
                    ctx,
                    question=str(payload.get("question", "")),
                    session_id=str(payload.get("session_id", "default")),
                    model_id=str(payload.get("model_id", "google/gemma-4-26B-A4B-it")),
                    provider=str(payload.get("provider", "vllm")),
                    user_selections=payload.get("user_selections"),
                    actor_id=actor,
                )
                return APIResponse(200, resp.model_dump())

            m_prom = self._QUERY_PROMOTE_RE.match(p)
            if m == "POST" and m_prom:
                res = self.service.promote_query_to_mdl(
                    ctx,
                    query_id=m_prom.group(1),
                    verified_sql=payload.get("verified_sql"),
                    question=payload.get("question"),
                    metric_id=payload.get("metric_id"),
                    display_name=str(payload.get("display_name", "Promoted Metric")),
                    entity_id=payload.get("entity_id"),
                    actor_id=actor,
                    synonyms=list(payload.get("synonyms") or ()),
                )
                return APIResponse(200, res)

            if m == "POST" and p == "/api/v1/query/promote-sql":
                res = self.service.promote_query_to_mdl(
                    ctx,
                    verified_sql=str(payload.get("verified_sql", "")),
                    question=payload.get("question"),
                    metric_id=payload.get("metric_id"),
                    display_name=str(payload.get("display_name", "Promoted Metric")),
                    entity_id=payload.get("entity_id"),
                    actor_id=actor,
                    synonyms=list(payload.get("synonyms") or ()),
                )
                return APIResponse(200, res)

            # ---- Improvement Cards Inbox ----
            if m == "GET" and p == "/api/v1/feedback/cards":
                status_filter = qparams.get("status")
                return APIResponse(
                    200,
                    {"cards": self.service.list_improvement_cards(ctx, status=status_filter)},
                )

            m_card = self._CARD_ACTION_RE.match(p)
            if m == "POST" and m_card:
                res = self.service.resolve_improvement_card(
                    ctx,
                    m_card.group(1),
                    action=m_card.group(2),  # type: ignore[arg-type]
                    actor_id=actor,
                )
                return APIResponse(200, res)

            # ---- Cube Core YAML Export ----
            if m == "GET" and p == "/api/v1/cube/export":
                return APIResponse(200, self.service.export_cube_bundle(ctx))

            return APIResponse(404, {"error": f"Route not found: {m} {p}"})

        except KeyError as exc:
            return APIResponse(404, {"error": str(exc)})
        except (ValidationError, ValueError) as exc:
            return APIResponse(422, {"error": str(exc)})
        except TenantIsolationError as exc:
            return APIResponse(403, {"error": str(exc)})


def create_authoring_app(service: AuthoringService | None = None) -> Any:
    """Create a FastAPI app mounting all M-H6 routes, or ``AuthoringAPIRouter`` in stdlib mode."""
    router = AuthoringAPIRouter(service=service)
    if FastAPI is None:
        return router

    app = FastAPI(
        title="Meridian BI Authoring & Feedback API",
        version="1.0.0",
        description="Multi-tenant Zero-YAML Semantic Authoring, Live Preview & Self-Reinforcing Feedback API.",
    )

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def _catchall(full_path: str, request: Request) -> Any:
        headers = dict(request.headers)
        qparams = dict(request.query_params)
        body: dict[str, Any] = {}
        if request.method in ("POST", "PUT", "PATCH"):
            try:
                raw = await request.json()
                if isinstance(raw, dict):
                    body = raw
            except Exception:
                body = {}
        resp = router.dispatch(
            request.method,
            "/" + full_path.lstrip("/"),
            headers=headers,
            body=body,
            query_params=qparams,
        )
        if resp.content_type.startswith("text/html") and HTMLResponse is not None:
            return HTMLResponse(content=str(resp.body), status_code=resp.status_code)
        return JSONResponse(content=resp.body, status_code=resp.status_code)

    app.state.authoring_router = router
    app.state.authoring_service = router.service
    return app


__all__ = [
    "APIResponse",
    "AuthoringAPIRouter",
    "create_authoring_app",
]
