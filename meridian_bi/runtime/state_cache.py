"""Multi-Turn Conversation State Ledger & Tenant-Scoped Semantic/AST Query Cache (M3.2).

Enforces AGENTS.md §3.1 & §3.3:
  - Never passes raw multi-turn chat transcripts to the LLM.
  - Persists a compact `ConversationState` (~250 tokens) under
    `t:{tenant_id}:session:{session_id}` with 30-minute TTL.
  - Caches verified SQL/AST + results under `t:{tenant_id}:sem_cache:{key}`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from meridian_bi.security.isolation import TenantContext, TenantScopedCache


@dataclass
class ConversationState:
    session_id: str
    tenant_id: str
    active_tables: list[str] = field(default_factory=list)
    active_metrics: list[str] = field(default_factory=list)
    active_segments: list[str] = field(default_factory=list)
    active_join_pins: list[str] = field(default_factory=list)
    active_filters: dict[str, str] = field(default_factory=dict)
    time_range: Optional[str] = None
    time_grain: Optional[str] = None
    group_by_dimensions: list[str] = field(default_factory=list)
    sort: Optional[str] = None
    limit: int = 1000
    last_verified_sql: Optional[str] = None
    last_sql_ast_summary: Optional[str] = None
    turn_count: int = 0

    def to_compact_summary(self) -> str:
        """Renders a compact ~250-token structured summary for the M-Schema packer."""
        parts: list[str] = [f"turn={self.turn_count}"]
        if self.active_tables:
            parts.append(f"tables=[{', '.join(self.active_tables[:6])}]")
        if self.active_metrics:
            parts.append(f"metrics=[{', '.join(self.active_metrics[:5])}]")
        if self.active_segments:
            parts.append(f"segments=[{', '.join(self.active_segments[:5])}]")
        if self.active_join_pins:
            parts.append(f"join_pins=[{', '.join(self.active_join_pins[:5])}]")
        if self.group_by_dimensions:
            parts.append(f"group_by=[{', '.join(self.group_by_dimensions[:4])}]")
        if self.active_filters:
            flts = ", ".join(f"{k}={v}" for k, v in list(self.active_filters.items())[:5])
            parts.append(f"filters={{{flts}}}")
        if self.time_range:
            parts.append(f"time_range={self.time_range}")
        if self.time_grain:
            parts.append(f"time_grain={self.time_grain}")
        if self.sort:
            parts.append(f"sort={self.sort}")
        parts.append(f"limit={self.limit}")
        if self.last_sql_ast_summary:
            parts.append(f"last_ast={self.last_sql_ast_summary[:180]}")
        elif self.last_verified_sql:
            parts.append(f"last_sql={self.last_verified_sql[:180]}")
        return " | ".join(parts)

    def to_cache_fingerprint(self) -> str:
        """Stable semantic state fingerprint for SemanticQueryCache (excludes turn_count/last_sql)."""
        return "|".join(
            [
                ",".join(sorted(self.active_join_pins)),
                ",".join(f"{k}={v}" for k, v in sorted(self.active_filters.items())),
                str(self.time_range or ""),
                str(self.time_grain or ""),
                ",".join(sorted(self.group_by_dimensions)),
                str(self.sort or ""),
                str(self.limit),
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "active_tables": list(self.active_tables),
            "active_metrics": list(self.active_metrics),
            "active_segments": list(self.active_segments),
            "active_join_pins": list(self.active_join_pins),
            "active_filters": dict(self.active_filters),
            "time_range": self.time_range,
            "time_grain": self.time_grain,
            "group_by_dimensions": list(self.group_by_dimensions),
            "sort": self.sort,
            "limit": self.limit,
            "last_verified_sql": self.last_verified_sql,
            "last_sql_ast_summary": self.last_sql_ast_summary,
            "turn_count": self.turn_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConversationState":
        return cls(
            session_id=data["session_id"],
            tenant_id=data["tenant_id"],
            active_tables=list(data.get("active_tables", [])),
            active_metrics=list(data.get("active_metrics", [])),
            active_segments=list(data.get("active_segments", [])),
            active_join_pins=list(data.get("active_join_pins", [])),
            active_filters=dict(data.get("active_filters", {})),
            time_range=data.get("time_range"),
            time_grain=data.get("time_grain"),
            group_by_dimensions=list(data.get("group_by_dimensions", [])),
            sort=data.get("sort"),
            limit=int(data.get("limit", 1000)),
            last_verified_sql=data.get("last_verified_sql"),
            last_sql_ast_summary=data.get("last_sql_ast_summary"),
            turn_count=int(data.get("turn_count", 0)),
        )


_GRAIN_RE = re.compile(r"\bby\s+(day|week|month|quarter|year)\b", re.IGNORECASE)
_TOP_LIMIT_RE = re.compile(r"\b(?:top|limit)\s+(\d{1,4})\b", re.IGNORECASE)


class ConversationStateLedger:
    """Manages per-session structured state under `t:{tenant_id}:session:{session_id}`."""

    DEFAULT_TTL_SECONDS = 1800.0  # 30 minutes

    def __init__(self, cache: TenantScopedCache, ttl_seconds: float = DEFAULT_TTL_SECONDS) -> None:
        self._cache = cache
        self._ttl_seconds = ttl_seconds

    def get_or_create(self, ctx: TenantContext, session_id: str) -> ConversationState:
        raw = self._cache.get(ctx, "session", session_id)
        if isinstance(raw, dict):
            return ConversationState.from_dict(raw)
        state = ConversationState(session_id=session_id, tenant_id=ctx.tenant_id)
        self.save(ctx, state)
        return state

    def save(self, ctx: TenantContext, state: ConversationState) -> str:
        return self._cache.set(
            ctx,
            "session",
            state.session_id,
            state.to_dict(),
            ttl_seconds=self._ttl_seconds,
        )

    def patch(
        self,
        ctx: TenantContext,
        session_id: str,
        *,
        tables: Optional[list[str]] = None,
        metrics: Optional[list[str]] = None,
        segments: Optional[list[str]] = None,
        join_pins: Optional[list[str]] = None,
        filters: Optional[dict[str, str]] = None,
        time_range: Optional[str] = None,
        time_grain: Optional[str] = None,
        group_by_dimensions: Optional[list[str]] = None,
        sort: Optional[str] = None,
        limit: Optional[int] = None,
        verified_sql: Optional[str] = None,
        sql_ast_summary: Optional[str] = None,
    ) -> ConversationState:
        state = self.get_or_create(ctx, session_id)
        if tables is not None:
            state.active_tables = list(dict.fromkeys(tables))
        if metrics is not None:
            state.active_metrics = list(dict.fromkeys(metrics))
        if segments is not None:
            state.active_segments = list(dict.fromkeys(segments))
        if join_pins is not None:
            state.active_join_pins = list(dict.fromkeys(join_pins))
        if filters is not None:
            state.active_filters.update(filters)
        if time_range is not None:
            state.time_range = time_range
        if time_grain is not None:
            state.time_grain = time_grain
        if group_by_dimensions is not None:
            state.group_by_dimensions = list(dict.fromkeys(group_by_dimensions))
        if sort is not None:
            state.sort = sort
        if limit is not None:
            state.limit = min(max(1, limit), 1000)
        if verified_sql is not None:
            state.last_verified_sql = verified_sql
        if sql_ast_summary is not None:
            state.last_sql_ast_summary = sql_ast_summary
        state.turn_count += 1
        self.save(ctx, state)
        return state

    def apply_followup_utterance(
        self,
        ctx: TenantContext,
        session_id: str,
        utterance: str,
    ) -> ConversationState:
        """Deterministically patches time_grain, limit, or role-playing pins from follow-ups."""
        state = self.get_or_create(ctx, session_id)
        m_grain = _GRAIN_RE.search(utterance)
        if m_grain:
            state.time_grain = m_grain.group(1).lower()
        m_lim = _TOP_LIMIT_RE.search(utterance)
        if m_lim:
            state.limit = min(1000, max(1, int(m_lim.group(1))))
        low = utterance.lower()
        if "billing" in low:
            state.active_join_pins = [
                p for p in state.active_join_pins if "shipping" not in p
            ]
            if "orders_to_billing_address" not in state.active_join_pins:
                state.active_join_pins.append("orders_to_billing_address")
        elif "shipping" in low:
            state.active_join_pins = [
                p for p in state.active_join_pins if "billing" not in p
            ]
            if "orders_to_shipping_address" not in state.active_join_pins:
                state.active_join_pins.append("orders_to_shipping_address")
        self.save(ctx, state)
        return state


class SemanticQueryCache:
    """Tenant-isolated semantic & AST query cache (`t:{tenant_id}:sem_cache:{hash}`)."""

    def __init__(self, cache: TenantScopedCache, ttl_seconds: float = 900.0) -> None:
        self._cache = cache
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def compute_cache_key(
        question: str,
        dialect: str,
        schema_version: int,
        state_summary: str = "",
        serving_mode: str = "mdl_sqlglot",
    ) -> str:
        norm_q = " ".join(question.strip().lower().split())
        payload = f"{serving_mode}|{dialect}|{schema_version}|{norm_q}|{state_summary}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def get(
        self,
        ctx: TenantContext,
        question: str,
        dialect: str,
        schema_version: int,
        state_summary: str = "",
        serving_mode: str = "mdl_sqlglot",
    ) -> Optional[dict[str, Any]]:
        key = self.compute_cache_key(
            question, dialect, schema_version, state_summary, serving_mode
        )
        return self._cache.get(ctx, "sem_cache", key)

    def set(
        self,
        ctx: TenantContext,
        question: str,
        dialect: str,
        schema_version: int,
        payload: dict[str, Any],
        state_summary: str = "",
        serving_mode: str = "mdl_sqlglot",
    ) -> str:
        key = self.compute_cache_key(
            question, dialect, schema_version, state_summary, serving_mode
        )
        return self._cache.set(
            ctx,
            "sem_cache",
            key,
            payload,
            ttl_seconds=self._ttl_seconds,
        )

    def invalidate_tenant(self, ctx: TenantContext) -> int:
        return self._cache.invalidate_namespace(ctx, "sem_cache")
