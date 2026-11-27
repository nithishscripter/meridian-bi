"""Multi-Tenant Isolation Primitives: UUID Validation, RLS Session SQL, and
Strictly Namespaced Cache (`t:{tenant_id}:{namespace}:{key}`).
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional


class TenantIsolationError(Exception):
    """Raised when an operation attempts an unprefixed or cross-tenant access."""


_SAFE_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9_.:/-]{1,128}$")


def validate_tenant_id(tenant_id: str) -> str:
    """Strictly validates a tenant UUID so it is safe for RLS session binding."""
    try:
        parsed = uuid.UUID(str(tenant_id).strip())
    except Exception as exc:
        raise TenantIsolationError(f"Invalid tenant_id UUID: '{tenant_id}'") from exc
    return str(parsed)


def build_rls_session_sql(tenant_id: str) -> str:
    """Generates transaction-scoped PostgreSQL RLS context binding statement."""
    clean_uuid = validate_tenant_id(tenant_id)
    return f"SET LOCAL app.current_tenant_id = '{clean_uuid}';"


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    actor_id: Optional[str] = None
    roles: tuple[str, ...] = ("viewer",)

    def __post_init__(self) -> None:
        validate_tenant_id(self.tenant_id)

    @property
    def rls_sql(self) -> str:
        return build_rls_session_sql(self.tenant_id)


class TenantScopedCache:
    """In-memory / Redis-compatible cache enforcing `t:{tenant_id}:{ns}:{key}`.

    Cross-tenant key sharing is structurally impossible: every read/write must
    supply an explicit `TenantContext` and namespace, and raw keys without the
    matching tenant prefix are rejected.
    """

    def __init__(self) -> None:
        # key -> (value, expires_at_monotonic | None)
        self._store: dict[str, tuple[Any, Optional[float]]] = {}

    @staticmethod
    def build_key(tenant_id: str, namespace: str, key: str) -> str:
        clean_tid = validate_tenant_id(tenant_id)
        if not _SAFE_SEGMENT_RE.match(namespace):
            raise TenantIsolationError(f"Invalid cache namespace: '{namespace}'")
        if not _SAFE_SEGMENT_RE.match(key):
            raise TenantIsolationError(f"Invalid cache key segment: '{key}'")
        return f"t:{clean_tid}:{namespace}:{key}"

    def set(
        self,
        ctx: TenantContext,
        namespace: str,
        key: str,
        value: Any,
        ttl_seconds: Optional[float] = 1800.0,
    ) -> str:
        full_key = self.build_key(ctx.tenant_id, namespace, key)
        expires_at = (time.monotonic() + ttl_seconds) if ttl_seconds is not None else None
        self._store[full_key] = (value, expires_at)
        return full_key

    def get(self, ctx: TenantContext, namespace: str, key: str) -> Optional[Any]:
        full_key = self.build_key(ctx.tenant_id, namespace, key)
        entry = self._store.get(full_key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at is not None and time.monotonic() > expires_at:
            self._store.pop(full_key, None)
            return None
        return value

    def get_raw_guarded(self, ctx: TenantContext, raw_key: str) -> Optional[Any]:
        """Guarded lookup that explicitly rejects keys belonging to another tenant."""
        expected_prefix = f"t:{ctx.tenant_id}:"
        if not raw_key.startswith(expected_prefix):
            raise TenantIsolationError(
                f"Cross-tenant cache access blocked: tenant '{ctx.tenant_id}' attempted to read '{raw_key}'."
            )
        entry = self._store.get(raw_key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at is not None and time.monotonic() > expires_at:
            self._store.pop(raw_key, None)
            return None
        return value

    def invalidate_namespace(self, ctx: TenantContext, namespace: str) -> int:
        prefix = f"t:{ctx.tenant_id}:{namespace}:"
        to_delete = [k for k in self._store if k.startswith(prefix)]
        for k in to_delete:
            self._store.pop(k, None)
        return len(to_delete)

    def keys_for_tenant(self, ctx: TenantContext) -> list[str]:
        prefix = f"t:{ctx.tenant_id}:"
        return sorted(k for k in self._store if k.startswith(prefix))
