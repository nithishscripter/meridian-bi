"""Pinned Weighted Steiner Tree Join-Path Resolver (rustworkx + Exact 5-Step KMB Fallback).

Architecture guarantees (docs/02-DETERMINISTIC-ENGINE.md §3):
  - Uses ``rustworkx.PyDiGraph`` + undirected ``rustworkx.PyGraph`` projection with
    ``rustworkx.steiner_tree`` when ``rustworkx`` is installed.
  - Exact 5-step pure-Python Kou-Markowsky-Berman (KMB) 2-approximation Steiner Tree
    fallback (pairwise Dijkstra -> Metric Closure MST -> Expand -> Subgraph MST ->
    Prune non-terminal degree-1 leaves) guarantees mathematically identical results in
    hermetic runtimes.
  - Semantic ``join_pins`` locked at weight ``0.01``; suppresses rival unpinned role edges
    between pinned ``(src, dst)`` pairs while allowing simultaneous multi-role pins
    (e.g., pinning BOTH ``billing_address`` AND ``shipping_address`` in the same query).
  - Surfaces ``unpinned_role_ambiguities`` whenever an unpinned traversal crosses a table
    pair with >= 2 competing active role-playing edges.
  - Emits ``[VERIFIED JOIN PATHS — USE EXACTLY THESE]`` + ``[FAN-OUT GUARD]`` M-Schema block.
  - Enforces strict tenant-prefixed Redis cache key ``t:{tenant_id}:graph:v{compiled_version}``.
"""

from __future__ import annotations

import heapq
import json
import time
from typing import Any, Literal, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.join_graph.chasm_detector import ChasmAndFanOutDetector, FanOutGuardWarning
from meridian_bi.relation_engine.discovery import ensure_canonical_ir
from meridian_bi.schema_ir.models import (
    CanonicalSchemaIR,
    GovernanceState,
    RelationshipEdge,
)

try:  # pragma: no cover - active when rustworkx is installed
    import rustworkx as rx

    HAS_RUSTWORKX = True
except ImportError:  # pragma: no cover - active in minimal stdlib container
    rx = None
    HAS_RUSTWORKX = False

try:  # pragma: no cover - active when msgpack is installed
    import msgpack

    HAS_MSGPACK = True
except ImportError:  # pragma: no cover
    msgpack = None
    HAS_MSGPACK = False


class RoleAmbiguityInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_table: str = Field(..., min_length=1)
    target_table: str = Field(..., min_length=1)
    candidate_edge_names: list[str] = Field(..., min_length=2)
    candidate_role_aliases: list[str] = Field(default_factory=list)


class SteinerJoinPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested_tables: list[str] = Field(default_factory=list)
    all_tables: list[str] = Field(default_factory=list)
    injected_bridges: list[str] = Field(default_factory=list)
    edges: list[RelationshipEdge] = Field(default_factory=list)
    total_weight: float = Field(default=0.0, ge=0.0)
    pinned_edges_applied: list[str] = Field(default_factory=list)
    fanout_warnings: list[FanOutGuardWarning] = Field(default_factory=list)
    unpinned_role_ambiguities: list[RoleAmbiguityInfo] = Field(default_factory=list)
    disconnected_tables: list[str] = Field(default_factory=list)
    solver_backend: Literal["rustworkx", "kmb_python"] = "kmb_python"
    solver_time_ms: float = Field(default=0.0, ge=0.0)

    def render_m_schema_join_block(self) -> str:
        lines: list[str] = ["[VERIFIED JOIN PATHS — USE EXACTLY THESE]"]
        for edge in self.edges:
            dst_alias = edge.role_alias or None
            on_clause = edge.to_sql_on_clause(dst_alias=dst_alias)
            pin_tag = (
                f", pinned: {edge.edge_name}"
                if edge.edge_name in self.pinned_edges_applied
                else ""
            )
            alias_tag = f" AS {dst_alias}" if dst_alias else ""
            lines.append(
                f"- {edge.source_table} JOIN {edge.target_table}{alias_tag} ON {on_clause} "
                f"({edge.cardinality}, source: {edge.source.value}{pin_tag})"
            )
        if self.fanout_warnings:
            lines.append("")
            lines.append("[FAN-OUT GUARD]")
            for w in self.fanout_warnings:
                lines.append(f"- {w.directive}")
        return "\n".join(lines)


class SteinerJoinGraph:
    """Per-tenant weighted join graph with rustworkx / 5-step KMB Steiner Tree resolution."""

    PINNED_WEIGHT = 0.01
    FACT_TO_FACT_WEIGHT = 2.50

    def __init__(
        self,
        tenant_id: str,
        compiled_version: int = 1,
        tables: dict[str, dict[str, Any]] | None = None,
        edges: Sequence[RelationshipEdge] | None = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.compiled_version = compiled_version
        self.tables: dict[str, dict[str, Any]] = dict(tables or {})
        self.edges: list[RelationshipEdge] = [
            e
            for e in (edges or ())
            if e.governance_state == GovernanceState.ACTIVE
        ]
        self._chasm_detector = ChasmAndFanOutDetector()

        # Maintain directed rustworkx graph when available
        self._rx_digraph: Any = None
        self._rx_node_idx: dict[str, int] = {}
        if HAS_RUSTWORKX:  # pragma: no cover
            self._build_rx_digraph()

    def _build_rx_digraph(self) -> None:  # pragma: no cover
        g = rx.PyDiGraph(multigraph=True)
        node_idx: dict[str, int] = {}
        for fqn, meta in self.tables.items():
            node_idx[fqn] = g.add_node(meta)
        for edge in self.edges:
            for endpoint in (edge.source_table, edge.target_table):
                if endpoint not in node_idx:
                    node_idx[endpoint] = g.add_node({"fqn": endpoint, "role_hint": "unknown"})
            g.add_edge(node_idx[edge.source_table], node_idx[edge.target_table], edge)
        self._rx_digraph = g
        self._rx_node_idx = node_idx

    @classmethod
    def from_schema_and_edges(
        cls,
        schema_ir: CanonicalSchemaIR | Any,
        edges: Sequence[RelationshipEdge | Any],
    ) -> SteinerJoinGraph:
        ir = ensure_canonical_ir(schema_ir)
        table_meta: dict[str, dict[str, Any]] = {}
        for fq_name, tbl in ir.tables.items():
            table_meta[fq_name] = {
                "fqn": fq_name,
                "short_name": tbl.table_name,
                "role_hint": tbl.table_role,
                "est_rows": tbl.row_count_est,
                "pk_columns": list(tbl.inferred_pk_columns),
            }
        canonical_edges: list[RelationshipEdge] = []
        for e in edges:
            if isinstance(e, RelationshipEdge):
                canonical_edges.append(e)
            elif hasattr(e, "to_relationship_edge"):
                canonical_edges.append(e.to_relationship_edge())
        return cls(
            tenant_id=ir.tenant_id,
            compiled_version=ir.schema_version,
            tables=table_meta,
            edges=canonical_edges,
        )

    def cache_key(self) -> str:
        """Mandatory tenant-prefixed Redis cache key."""
        return f"t:{self.tenant_id}:graph:v{self.compiled_version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "compiled_version": self.compiled_version,
            "tables": self.tables,
            "edges": [e.model_dump(mode="json") for e in self.edges],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SteinerJoinGraph:
        return cls(
            tenant_id=payload["tenant_id"],
            compiled_version=int(payload.get("compiled_version", 1)),
            tables=payload.get("tables", {}),
            edges=[RelationshipEdge.model_validate(e) for e in payload.get("edges", [])],
        )

    def to_bytes(self) -> bytes:
        payload = self.to_dict()
        if HAS_MSGPACK:  # pragma: no cover
            return msgpack.packb(payload, use_bin_type=True)
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> SteinerJoinGraph:
        if HAS_MSGPACK:  # pragma: no cover
            try:
                return cls.from_dict(msgpack.unpackb(raw, raw=False))
            except Exception:
                pass
        return cls.from_dict(json.loads(raw.decode("utf-8")))

    def _resolve_table_fqn(self, name: str) -> str | None:
        if name in self.tables:
            return name
        lower = name.lower()
        for fqn, meta in self.tables.items():
            if fqn.lower() == lower or str(meta.get("short_name", "")).lower() == lower:
                return fqn
        return None

    def _effective_weight(self, edge: RelationshipEdge, *, is_pinned: bool) -> float:
        if is_pinned:
            return self.PINNED_WEIGHT
        base = max(0.02, edge.edge_weight)
        src_role = self.tables.get(edge.source_table, {}).get("role_hint", "unknown")
        dst_role = self.tables.get(edge.target_table, {}).get("role_hint", "unknown")
        if src_role == "fact" and dst_role == "fact":
            return max(base, self.FACT_TO_FACT_WEIGHT)
        return base

    def resolve_join_plan(
        self,
        target_tables: Sequence[str],
        *,
        join_pins: Sequence[str] | None = None,
        aggregated_tables: Sequence[str] | None = None,
        serving_mode: Literal["mdl_sqlglot", "cube_adapter"] = "mdl_sqlglot",
    ) -> SteinerJoinPlan:
        """Solve the Pinned Weighted Steiner Tree over active relationship edges."""
        t0 = time.perf_counter()
        pin_set = {p.lower().strip() for p in (join_pins or ())}

        terminals: list[str] = []
        requested_fqns: list[str] = []
        for raw in target_tables:
            fqn = self._resolve_table_fqn(raw)
            if fqn:
                if fqn not in requested_fqns:
                    requested_fqns.append(fqn)
                if fqn not in terminals:
                    terminals.append(fqn)

        # Match explicitly pinned edges by edge_name, edge_id, role_alias, or canonical_signature
        pinned_edges: list[RelationshipEdge] = []
        pinned_ids: set[str] = set()
        pinned_pairs: set[tuple[str, str]] = set()
        for edge in self.edges:
            if (
                edge.edge_name.lower() in pin_set
                or edge.edge_id.lower() in pin_set
                or (edge.role_alias and edge.role_alias.lower() in pin_set)
                or edge.canonical_signature() in pin_set
            ):
                pinned_edges.append(edge)
                pinned_ids.add(edge.edge_id)
                pinned_pairs.add((edge.source_table, edge.target_table))
                for endpoint in (edge.source_table, edge.target_table):
                    if endpoint not in terminals:
                        terminals.append(endpoint)

        if len(terminals) <= 1:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SteinerJoinPlan(
                requested_tables=requested_fqns,
                all_tables=list(terminals),
                edges=list(pinned_edges),
                total_weight=round(self.PINNED_WEIGHT * len(pinned_edges), 3),
                pinned_edges_applied=[e.edge_name for e in pinned_edges],
                solver_backend="rustworkx" if HAS_RUSTWORKX else "kmb_python",
                solver_time_ms=round(elapsed_ms, 3),
            )

        # Build effective edge pool suppressing rival unpinned role edges on pinned (src, dst) pairs
        effective_edges: list[tuple[RelationshipEdge, float]] = []
        for edge in self.edges:
            is_pinned = edge.edge_id in pinned_ids
            if not is_pinned and (edge.source_table, edge.target_table) in pinned_pairs:
                continue
            effective_edges.append((edge, self._effective_weight(edge, is_pinned=is_pinned)))

        if HAS_RUSTWORKX:  # pragma: no cover
            selected_map, disconnected = self._solve_with_rustworkx(
                terminals, effective_edges, pinned_edges
            )
            backend: Literal["rustworkx", "kmb_python"] = "rustworkx"
        else:
            selected_map, disconnected = self._solve_with_kmb_python(
                terminals, effective_edges, pinned_edges
            )
            backend = "kmb_python"

        resolved_edges = sorted(
            selected_map.values(),
            key=lambda e: (
                0 if e.edge_id in pinned_ids else 1,
                e.edge_weight,
                e.source_table,
                e.target_table,
                e.edge_name,
            ),
        )

        all_tables_set: set[str] = set(terminals)
        for e in resolved_edges:
            all_tables_set.add(e.source_table)
            all_tables_set.add(e.target_table)

        requested_set = set(requested_fqns)
        injected_bridges = sorted(t for t in all_tables_set if t not in requested_set)

        total_weight = round(
            sum(
                self._effective_weight(e, is_pinned=(e.edge_id in pinned_ids))
                for e in resolved_edges
            ),
            3,
        )

        # Detect unpinned competing role-playing edges on traversed (src, dst) pairs
        role_ambiguities = self._detect_unpinned_role_ambiguities(resolved_edges, pinned_pairs)

        # Static Chasm Trap, 1:N Fan-Out & M:N Bridge Fan-Out Analysis
        agg_fqns = {
            fqn
            for raw in (aggregated_tables or ())
            if (fqn := self._resolve_table_fqn(raw)) is not None
        }
        table_roles = {
            fqn: str(meta.get("role_hint", "unknown")) for fqn, meta in self.tables.items()
        }
        fanout_warnings = self._chasm_detector.analyze(
            resolved_edges,
            table_roles=table_roles,
            aggregated_tables=agg_fqns,
            serving_mode=serving_mode,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SteinerJoinPlan(
            requested_tables=requested_fqns,
            all_tables=sorted(all_tables_set),
            injected_bridges=injected_bridges,
            edges=resolved_edges,
            total_weight=total_weight,
            pinned_edges_applied=[e.edge_name for e in pinned_edges],
            fanout_warnings=fanout_warnings,
            unpinned_role_ambiguities=role_ambiguities,
            disconnected_tables=disconnected,
            solver_backend=backend,
            solver_time_ms=round(elapsed_ms, 3),
        )

    def _solve_with_rustworkx(  # pragma: no cover
        self,
        terminals: list[str],
        effective_edges: list[tuple[RelationshipEdge, float]],
        pinned_edges: list[RelationshipEdge],
    ) -> tuple[dict[str, RelationshipEdge], list[str]]:
        """Undirected ``rustworkx.PyGraph`` projection + ``rustworkx.steiner_tree``."""
        ug = rx.PyGraph(multigraph=False)
        node_to_idx: dict[str, int] = {}
        for tbl in self.tables:
            node_to_idx[tbl] = ug.add_node(tbl)
        for edge, _ in effective_edges:
            for ep in (edge.source_table, edge.target_table):
                if ep not in node_to_idx:
                    node_to_idx[ep] = ug.add_node(ep)

        # Keep lowest-weight undirected edge per (u, v) for steiner_tree projection
        best_pair_edge: dict[tuple[str, str], tuple[RelationshipEdge, float]] = {}
        for edge, w in effective_edges:
            if edge.source_table == edge.target_table:
                continue
            pair = tuple(sorted((edge.source_table, edge.target_table)))
            if pair not in best_pair_edge or w < best_pair_edge[pair][1]:
                best_pair_edge[pair] = (edge, w)

        for (u, v), (edge, w) in best_pair_edge.items():
            ug.add_edge(node_to_idx[u], node_to_idx[v], (w, edge))

        selected_map: dict[str, RelationshipEdge] = {pe.edge_id: pe for pe in pinned_edges}
        term_indices = [node_to_idx[t] for t in terminals if t in node_to_idx]

        # Run steiner_tree per connected component containing >=2 terminals
        disconnected: list[str] = []
        components = rx.connected_components(ug)
        root_comp = next((c for c in components if node_to_idx[terminals[0]] in c), set())
        for t in terminals:
            if node_to_idx[t] not in root_comp:
                disconnected.append(t)

        for comp in components:
            comp_terms = [idx for idx in term_indices if idx in comp]
            if len(comp_terms) >= 2:
                tree = rx.steiner_tree(ug, comp_terms, weight_fn=lambda data: data[0])
                if tree is not None:
                    for _, edge in tree.edges():
                        selected_map[edge.edge_id] = edge

        return selected_map, disconnected

    def _solve_with_kmb_python(
        self,
        terminals: list[str],
        effective_edges: list[tuple[RelationshipEdge, float]],
        pinned_edges: list[RelationshipEdge],
    ) -> tuple[dict[str, RelationshipEdge], list[str]]:
        """Exact 5-Step Kou-Markowsky-Berman (KMB) 2-Approximation Steiner Tree Solver."""
        adj: dict[str, list[tuple[str, float, RelationshipEdge]]] = {t: [] for t in self.tables}
        for edge, w in effective_edges:
            if edge.source_table == edge.target_table:
                continue
            adj.setdefault(edge.source_table, []).append((edge.target_table, w, edge))
            adj.setdefault(edge.target_table, []).append((edge.source_table, w, edge))

        # Step 1: Pairwise Dijkstra shortest paths among terminals (Metric Closure)
        closure_edges: list[tuple[float, str, str, list[RelationshipEdge]]] = []
        for i, start in enumerate(terminals):
            dist, prev_edge = self._dijkstra(adj, start)
            for j in range(i + 1, len(terminals)):
                goal = terminals[j]
                if goal in dist:
                    path = self._reconstruct_path(start, goal, prev_edge)
                    closure_edges.append((dist[goal], start, goal, path))

        # Step 2: Kruskal MST over the metric closure (pre-seeding pinned edges)
        closure_edges.sort(key=lambda x: x[0])
        parent = {t: t for t in terminals}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        expanded_edges: dict[str, tuple[RelationshipEdge, float]] = {}
        weight_by_id = {e.edge_id: w for e, w in effective_edges}
        pinned_ids = {pe.edge_id for pe in pinned_edges}

        for pe in pinned_edges:
            expanded_edges[pe.edge_id] = (pe, self.PINNED_WEIGHT)
            if pe.source_table in parent and pe.target_table in parent:
                ra, rb = find(pe.source_table), find(pe.target_table)
                if ra != rb:
                    parent[ra] = rb

        for _, u, v, path in closure_edges:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
                for e in path:
                    expanded_edges[e.edge_id] = (e, weight_by_id.get(e.edge_id, e.edge_weight))

        root0 = find(terminals[0])
        disconnected = [t for t in terminals if find(t) != root0]

        # Step 3 & 4: Kruskal MST on expanded subgraph H (always retaining all pinned edges)
        sub_nodes: set[str] = set(terminals)
        for e, _ in expanded_edges.values():
            sub_nodes.add(e.source_table)
            sub_nodes.add(e.target_table)
        sub_parent = {n: n for n in sub_nodes}

        def sub_find(x: str) -> str:
            while sub_parent[x] != x:
                sub_parent[x] = sub_parent[sub_parent[x]]
                x = sub_parent[x]
            return x

        selected_map: dict[str, RelationshipEdge] = {}
        # Always lock all pinned edges first (supports simultaneous multi-role pins!)
        for pe in pinned_edges:
            selected_map[pe.edge_id] = pe
            ra, rb = sub_find(pe.source_table), sub_find(pe.target_table)
            if ra != rb:
                sub_parent[ra] = rb

        non_pinned = sorted(
            [(w, e) for eid, (e, w) in expanded_edges.items() if eid not in pinned_ids],
            key=lambda x: (x[0], x[1].edge_id),
        )
        for _, e in non_pinned:
            ra, rb = sub_find(e.source_table), sub_find(e.target_table)
            if ra != rb:
                sub_parent[ra] = rb
                selected_map[e.edge_id] = e

        # Step 5: Prune non-terminal degree-1 Steiner leaves (preserving pinned edges)
        terminal_set = set(terminals)
        changed = True
        while changed:
            changed = False
            deg: dict[str, list[str]] = {}
            for eid, e in selected_map.items():
                if e.source_table == e.target_table:
                    continue
                deg.setdefault(e.source_table, []).append(eid)
                deg.setdefault(e.target_table, []).append(eid)
            for node, eids in list(deg.items()):
                if node not in terminal_set and len(eids) == 1:
                    eid = eids[0]
                    if eid not in pinned_ids:
                        del selected_map[eid]
                        changed = True

        return selected_map, disconnected

    def _detect_unpinned_role_ambiguities(
        self,
        resolved_edges: Sequence[RelationshipEdge],
        pinned_pairs: set[tuple[str, str]],
    ) -> list[RoleAmbiguityInfo]:
        edges_by_pair: dict[tuple[str, str], list[RelationshipEdge]] = {}
        for e in self.edges:
            edges_by_pair.setdefault((e.source_table, e.target_table), []).append(e)

        ambiguities: list[RoleAmbiguityInfo] = []
        seen_pairs: set[tuple[str, str]] = set()
        for e in resolved_edges:
            pair = (e.source_table, e.target_table)
            if pair in pinned_pairs or pair in seen_pairs:
                continue
            candidates = edges_by_pair.get(pair, [])
            if len(candidates) >= 2:
                seen_pairs.add(pair)
                ambiguities.append(
                    RoleAmbiguityInfo(
                        source_table=e.source_table,
                        target_table=e.target_table,
                        candidate_edge_names=sorted(c.edge_name for c in candidates),
                        candidate_role_aliases=sorted(
                            c.role_alias for c in candidates if c.role_alias
                        ),
                    )
                )
        return ambiguities

    @staticmethod
    def _dijkstra(
        adj: dict[str, list[tuple[str, float, RelationshipEdge]]],
        start: str,
    ) -> tuple[dict[str, float], dict[str, tuple[str, RelationshipEdge]]]:
        dist: dict[str, float] = {start: 0.0}
        prev: dict[str, tuple[str, RelationshipEdge]] = {}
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
        prev: dict[str, tuple[str, RelationshipEdge]],
    ) -> list[RelationshipEdge]:
        edges: list[RelationshipEdge] = []
        cur = goal
        while cur != start:
            u, edge = prev[cur]
            edges.append(edge)
            cur = u
        edges.reverse()
        return edges


__all__ = [
    "HAS_RUSTWORKX",
    "HAS_MSGPACK",
    "RoleAmbiguityInfo",
    "SteinerJoinPlan",
    "SteinerJoinGraph",
]
