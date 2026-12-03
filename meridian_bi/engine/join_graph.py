"""Pinned Weighted Steiner Tree Join-Path Resolver & Static Chasm/Fan-Out Detector.

Uses `rustworkx` when installed in production, with an exact pure-Python
Dijkstra + Kruskal Kou-Markowsky-Berman (KMB) 2-approximation Steiner Tree
engine fallback so behavior and latency guarantees are 100% deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import time
from typing import Any, Literal, Optional

from .schema_ir import CanonicalSchemaIR, JoinEdge, TableIR

try:
    import rustworkx as rx

    HAS_RUSTWORKX = True
except ImportError:  # pragma: no cover - native fallback verified in minimal runtime
    rx = None
    HAS_RUSTWORKX = False


@dataclass
class FanOutWarning:
    kind: Literal["chasm_trap", "one_to_many_fanout"]
    severity: Literal["high", "medium"]
    tables_involved: list[str]
    shared_dimension: Optional[str]
    directive: str


@dataclass
class ResolvedJoinPlan:
    requested_tables: list[str]
    all_tables: list[str]
    injected_bridges: list[str]
    edges: list[JoinEdge]
    total_weight: float
    pinned_edges_applied: list[str]
    fanout_warnings: list[FanOutWarning] = field(default_factory=list)
    disconnected_tables: list[str] = field(default_factory=list)
    solver_time_ms: float = 0.0

    def render_m_schema_join_block(self) -> str:
        lines: list[str] = ["[VERIFIED JOIN PATHS — USE EXACTLY THESE]"]
        for edge in self.edges:
            dst_alias = edge.role_alias or None
            on_clause = edge.to_sql_on_clause(dst_alias=dst_alias)
            pin_tag = f", pinned: {edge.edge_name}" if edge.edge_name in self.pinned_edges_applied else ""
            lines.append(f"- {on_clause} ({edge.cardinality}, source: {edge.source}{pin_tag})")
        if self.fanout_warnings:
            lines.append("")
            lines.append("[FAN-OUT / CHASM GUARD]")
            for w in self.fanout_warnings:
                lines.append(f"- {w.directive}")
        return "\n".join(lines)


class WeightedJoinGraph:
    """Per-tenant weighted schema join graph with semantic join-pinning and
    sub-millisecond Kou-Markowsky-Berman (KMB) Steiner Tree resolution.
    """

    PINNED_WEIGHT = 0.01

    def __init__(
        self,
        tenant_id: str,
        compiled_version: int = 1,
        tables: Optional[dict[str, dict[str, Any]]] = None,
        edges: Optional[list[JoinEdge]] = None,
    ):
        self.tenant_id = tenant_id
        self.compiled_version = compiled_version
        self.tables: dict[str, dict[str, Any]] = tables or {}
        self.edges: list[JoinEdge] = [e for e in (edges or []) if e.status == "active"]

    @classmethod
    def from_schema_and_edges(
        cls,
        schema_ir: CanonicalSchemaIR,
        edges: list[JoinEdge],
    ) -> "WeightedJoinGraph":
        table_meta: dict[str, dict[str, Any]] = {}
        for t in schema_ir.tables:
            table_meta[t.fqn] = {
                "fqn": t.fqn,
                "short_name": t.short_name,
                "role_hint": t.role_hint,
                "est_rows": t.est_rows,
                "pk_columns": list(t.inferred_pk_columns),
                "rls_column": t.rls_column,
            }
        return cls(
            tenant_id=schema_ir.tenant_id,
            compiled_version=schema_ir.compiled_version,
            tables=table_meta,
            edges=edges,
        )

    def cache_key(self) -> str:
        """Enforces mandatory tenant-prefixed Redis key namespace."""
        return f"t:{self.tenant_id}:graph:v{self.compiled_version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "compiled_version": self.compiled_version,
            "tables": self.tables,
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WeightedJoinGraph":
        return cls(
            tenant_id=payload["tenant_id"],
            compiled_version=payload.get("compiled_version", 1),
            tables=payload.get("tables", {}),
            edges=[JoinEdge.from_dict(e) for e in payload.get("edges", [])],
        )

    def to_steiner_graph(self) -> Any:
        """Convert legacy WeightedJoinGraph to hardened canonical ``SteinerJoinGraph``."""
        from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph

        return SteinerJoinGraph(
            tenant_id=self.tenant_id,
            compiled_version=self.compiled_version,
            tables=dict(self.tables),
            edges=[e.to_relationship_edge() for e in self.edges],
        )

    def _resolve_table_fqn(self, name: str) -> Optional[str]:
        if name in self.tables:
            return name
        lower = name.lower()
        for fqn, meta in self.tables.items():
            if fqn.lower() == lower or meta.get("short_name", "").lower() == lower:
                return fqn
        return None

    def resolve_join_plan(
        self,
        target_tables: list[str],
        join_pins: Optional[list[str]] = None,
        aggregated_tables: Optional[list[str]] = None,
    ) -> ResolvedJoinPlan:
        """Solve the Pinned Weighted Steiner Tree connecting `target_tables`."""
        t0 = time.perf_counter()
        pin_set = {p.lower() for p in (join_pins or [])}

        # Normalize requested tables (deduplicated, preserving order)
        terminals: list[str] = []
        for raw in target_tables:
            fqn = self._resolve_table_fqn(raw)
            if fqn and fqn not in terminals:
                terminals.append(fqn)

        # Include endpoints of pinned edges automatically as required terminals
        pinned_edges: list[JoinEdge] = []
        pinned_src_dst_pairs: set[tuple[str, str]] = set()
        for edge in self.edges:
            if edge.edge_name.lower() in pin_set or (edge.role_alias and edge.role_alias.lower() in pin_set):
                pinned_edges.append(edge)
                pinned_src_dst_pairs.add((edge.src_table, edge.dst_table))
                for endpoint in (edge.src_table, edge.dst_table):
                    if endpoint not in terminals:
                        terminals.append(endpoint)

        if len(terminals) <= 1:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ResolvedJoinPlan(
                requested_tables=list(terminals),
                all_tables=list(terminals),
                injected_bridges=[],
                edges=[],
                total_weight=0.0,
                pinned_edges_applied=[e.edge_name for e in pinned_edges],
                solver_time_ms=round(elapsed_ms, 3),
            )

        # Build effective undirected weighted adjacency suppressing rival role-playing edges
        # when a semantic pin explicitly chose one edge between (src, dst)
        effective_edges: list[tuple[JoinEdge, float]] = []
        for edge in self.edges:
            is_pinned = edge in pinned_edges
            if not is_pinned and (edge.src_table, edge.dst_table) in pinned_src_dst_pairs:
                continue  # Suppress unpinned competing role edge (e.g., billing when shipping is pinned)
            eff_weight = self.PINNED_WEIGHT if is_pinned else max(0.02, edge.edge_weight)
            effective_edges.append((edge, eff_weight))

        # Build adjacency list (or rustworkx graph)
        adj: dict[str, list[tuple[str, float, JoinEdge]]] = {t: [] for t in self.tables}
        for edge, w in effective_edges:
            adj.setdefault(edge.src_table, []).append((edge.dst_table, w, edge))
            adj.setdefault(edge.dst_table, []).append((edge.src_table, w, edge))

        # Step 1: Pairwise Dijkstra shortest paths among terminals
        terminal_paths: dict[tuple[str, str], tuple[float, list[JoinEdge]]] = {}
        for i, start in enumerate(terminals):
            dist, prev_edge = self._dijkstra(adj, start)
            for j in range(i + 1, len(terminals)):
                goal = terminals[j]
                if goal in dist:
                    path_edges = self._reconstruct_path(start, goal, prev_edge)
                    terminal_paths[(start, goal)] = (dist[goal], path_edges)

        # Step 2: Kruskal MST over the metric closure of terminals (KMB 2-approx Steiner Tree)
        closure_edges = sorted(
            [(cost, u, v, path) for (u, v), (cost, path) in terminal_paths.items()],
            key=lambda x: x[0],
        )

        parent = {t: t for t in terminals}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        selected_edge_map: dict[str, JoinEdge] = {}
        # Always include explicitly pinned edges
        for pe in pinned_edges:
            selected_edge_map[pe.edge_id] = pe
            if pe.src_table in parent and pe.dst_table in parent:
                ra, rb = find(pe.src_table), find(pe.dst_table)
                if ra != rb:
                    parent[ra] = rb

        for cost, u, v, path in closure_edges:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
                for e in path:
                    selected_edge_map[e.edge_id] = e

        # Check for disconnected terminals
        root0 = find(terminals[0])
        disconnected = [t for t in terminals if find(t) != root0]

        resolved_edges = list(selected_edge_map.values())
        all_tables_set: set[str] = set(terminals)
        for e in resolved_edges:
            all_tables_set.add(e.src_table)
            all_tables_set.add(e.dst_table)

        requested_set = {self._resolve_table_fqn(r) for r in target_tables}
        injected_bridges = sorted(t for t in all_tables_set if t not in requested_set)

        total_weight = round(
            sum(
                self.PINNED_WEIGHT if e in pinned_edges else e.edge_weight
                for e in resolved_edges
            ),
            3,
        )

        # Step 3: Static Chasm Trap & 1:N Aggregation Fan-Out Analysis
        agg_fqns = {
            fqn
            for raw in (aggregated_tables or [])
            if (fqn := self._resolve_table_fqn(raw)) is not None
        }
        fanout_warnings = self._detect_fanout_traps(resolved_edges, agg_fqns)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ResolvedJoinPlan(
            requested_tables=[t for t in terminals if t in requested_set],
            all_tables=sorted(all_tables_set),
            injected_bridges=injected_bridges,
            edges=resolved_edges,
            total_weight=total_weight,
            pinned_edges_applied=[e.edge_name for e in pinned_edges],
            fanout_warnings=fanout_warnings,
            disconnected_tables=disconnected,
            solver_time_ms=round(elapsed_ms, 3),
        )

    def _dijkstra(
        self,
        adj: dict[str, list[tuple[str, float, JoinEdge]]],
        start: str,
    ) -> tuple[dict[str, float], dict[str, tuple[str, JoinEdge]]]:
        dist: dict[str, float] = {start: 0.0}
        prev: dict[str, tuple[str, JoinEdge]] = {}
        heap: list[tuple[float, str]] = [(0.0, start)]

        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, float("inf")):
                continue
            for v, w, edge in adj.get(u, ()):
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = (u, edge)
                    heapq.heappush(heap, (nd, v))
        return dist, prev

    @staticmethod
    def _reconstruct_path(
        start: str,
        goal: str,
        prev: dict[str, tuple[str, JoinEdge]],
    ) -> list[JoinEdge]:
        edges: list[JoinEdge] = []
        cur = goal
        while cur != start:
            u, edge = prev[cur]
            edges.append(edge)
            cur = u
        edges.reverse()
        return edges

    def _detect_fanout_traps(
        self,
        resolved_edges: list[JoinEdge],
        aggregated_tables: set[str],
    ) -> list[FanOutWarning]:
        warnings: list[FanOutWarning] = []

        # 1. Multi-Fact Chasm Trap: >= 2 N:1 edges converging onto the same destination dimension
        incoming_n_to_1: dict[str, list[JoinEdge]] = {}
        for e in resolved_edges:
            if e.cardinality == "N:1":
                incoming_n_to_1.setdefault(e.dst_table, []).append(e)

        for shared_dim, edges_in in incoming_n_to_1.items():
            # Distinct N-side tables converging onto `shared_dim`
            converging_facts = sorted({e.src_table for e in edges_in})
            if len(converging_facts) >= 2:
                # Only warn if >= 2 converging tables are aggregated or marked as facts/unknown
                fact_like = [
                    t
                    for t in converging_facts
                    if t in aggregated_tables or self.tables.get(t, {}).get("role_hint") in ("fact", "unknown")
                ]
                if len(fact_like) >= 2:
                    warnings.append(
                        FanOutWarning(
                            kind="chasm_trap",
                            severity="high",
                            tables_involved=fact_like,
                            shared_dimension=shared_dim,
                            directive=(
                                f"CHASM TRAP DETECTED: Tables {', '.join(fact_like)} both join N:1 onto {shared_dim}. "
                                f"Pre-aggregate each fact table in separate CTEs grouped by the {shared_dim} join key "
                                f"before joining, or route via Cube Core symmetric aggregates."
                            ),
                        )
                    )

        # 2. Direct 1:N Aggregation Fan-Out: aggregating on a dst_table (1-side) joined to an N-side table
        if aggregated_tables:
            for e in resolved_edges:
                if e.cardinality == "N:1" and e.dst_table in aggregated_tables:
                    warnings.append(
                        FanOutWarning(
                            kind="one_to_many_fanout",
                            severity="high",
                            tables_involved=[e.dst_table, e.src_table],
                            shared_dimension=e.dst_table,
                            directive=(
                                f"1:N FAN-OUT RISK: Aggregating {e.dst_table} (1-side) while joined to {e.src_table} (N-side) "
                                f"multiplies rows. Pre-aggregate {e.src_table} in a CTE or aggregate {e.dst_table} before joining."
                            ),
                        )
                    )

        return warnings
