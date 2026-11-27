"""FastAPI Application Shell & Per-Request Tenant RLS Middleware (M0.3).

Designed to mount cleanly on FastAPI (`uvicorn meridian_bi.api.app:app`) when
installed via `pyproject.toml`, while exposing `MeridianServiceController` for
direct zero-dependency integration testing in stdlib-only CI environments.
"""

from __future__ import annotations

from typing import Any, Optional

from meridian_bi.engine import (
    DialectRegistry,
    MultiDialectDDLParser,
    PKFKInferenceEngine,
    WeightedJoinGraph,
)
from meridian_bi.models import ModelProfileResolver
from meridian_bi.security import (
    CredentialVault,
    LocalDevEnvelopeKMS,
    TenantContext,
    TenantIsolationError,
    TenantScopedCache,
    validate_tenant_id,
)

try:
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import JSONResponse
except Exception:  # pragma: no cover - FastAPI optional in hermetic stdlib test runner
    FastAPI = None  # type: ignore[assignment]
    Header = None  # type: ignore[assignment]
    HTTPException = Exception  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]


class MeridianServiceController:
    """Stateless orchestration controller enforcing TenantContext on every call."""

    def __init__(
        self,
        vault: Optional[CredentialVault] = None,
        cache: Optional[TenantScopedCache] = None,
        model_resolver: Optional[ModelProfileResolver] = None,
    ) -> None:
        self.vault = vault or CredentialVault(LocalDevEnvelopeKMS())
        self.cache = cache or TenantScopedCache()
        self.model_resolver = model_resolver or ModelProfileResolver()

    def build_tenant_context(self, tenant_id_header: Optional[str]) -> TenantContext:
        if not tenant_id_header:
            raise TenantIsolationError("Missing mandatory X-Tenant-ID header.")
        return TenantContext(tenant_id=validate_tenant_id(tenant_id_header))

    def resolve_model_profile(
        self,
        model_id: str,
        provider: str = "vllm",
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        profile = self.model_resolver.resolve(model_id=model_id, provider=provider, provider_metadata=metadata)
        return profile.to_dict()

    def ingest_ddl_for_tenant(
        self,
        ctx: TenantContext,
        ddl_sql: str,
        dialect: str = "postgres",
    ) -> dict[str, Any]:
        canonical_dialect = DialectRegistry.get(dialect).canonical_name
        parser = MultiDialectDDLParser()
        ir = parser.parse(ddl_sql, tenant_id=ctx.tenant_id, dialect=canonical_dialect)
        inferred = PKFKInferenceEngine().infer(ir)
        graph = WeightedJoinGraph.from_schema_and_edges(ir, inferred.edges)

        # Store strictly under tenant-prefixed cache keys
        graph_key = self.cache.set(ctx, "join_graph", "latest", graph.to_dict())
        return {
            "tenant_id": ctx.tenant_id,
            "rls_session_sql": ctx.rls_sql,
            "dialect": canonical_dialect,
            "table_count": len(ir.tables),
            "edge_count": len(inferred.edges),
            "bridge_tables": sorted(inferred.bridge_tables),
            "cache_key": graph_key,
        }


def create_app(controller: Optional[MeridianServiceController] = None) -> Any:
    """Builds the FastAPI application with mandatory X-Tenant-ID RLS middleware."""
    ctrl = controller or MeridianServiceController()
    if FastAPI is None:
        return ctrl

    app = FastAPI(
        title="Meridian BI API",
        version="0.2.0",
        description="Multi-tenant, model-agnostic conversational BI engine.",
    )

    @app.middleware("http")
    async def tenant_rls_middleware(request: Request, call_next: Any) -> Any:
        if request.url.path in ("/health", "/v1/dialects", "/v1/models/resolve"):
            return await call_next(request)
        tenant_header = request.headers.get("X-Tenant-ID")
        try:
            ctx = ctrl.build_tenant_context(tenant_header)
        except TenantIsolationError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        request.state.tenant_context = ctx
        # Production asyncpg session executes `ctx.rls_sql` inside each transaction
        request.state.rls_sql = ctx.rls_sql
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "supported_dialects": DialectRegistry.supported_dialects()}

    @app.get("/v1/dialects")
    async def list_dialects() -> dict[str, Any]:
        return {"dialects": DialectRegistry.supported_dialects()}

    @app.post("/v1/models/resolve")
    async def resolve_model(payload: dict[str, Any]) -> dict[str, Any]:
        model_id = str(payload.get("model_id", "google/gemma-4-26B-A4B-it"))
        provider = str(payload.get("provider", "vllm"))
        meta = payload.get("metadata") or {}
        return ctrl.resolve_model_profile(model_id=model_id, provider=provider, metadata=meta)

    @app.post("/v1/tenants/{tenant_id}/ingest/ddl")
    async def ingest_ddl(tenant_id: str, payload: dict[str, Any], request: Request) -> dict[str, Any]:
        ctx: TenantContext = request.state.tenant_context
        if ctx.tenant_id != validate_tenant_id(tenant_id):
            raise HTTPException(status_code=403, detail="Path tenant_id does not match X-Tenant-ID header.")
        return ctrl.ingest_ddl_for_tenant(
            ctx=ctx,
            ddl_sql=str(payload.get("ddl_sql", "")),
            dialect=str(payload.get("dialect", "postgres")),
        )

    return app
