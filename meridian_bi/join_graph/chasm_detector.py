"""Static Chasm Trap, 1:N Aggregation Fan-Out, and M:N Bridge Fan-Out Detector.

Detects:
  1. Direct & transitive Multi-Fact Chasm Traps (2+ fact/aggregated N:1 branches
     converging onto a shared dimension without false positives on linear snowflake chains).
  2. Direct 1:N Aggregation Fan-Out (aggregating on the 1-side joined to an N-side table).
  3. M:N Bridge Fan-Out (traversing a bridge table when aggregating either endpoint).
"""

from __future__ import annotations

from typing import Literal, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.schema_ir.models import RelationshipEdge


class FanOutGuardWarning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["chasm_trap", "one_to_many_fanout", "bridge_mn_fanout"]
    severity: Literal["high", "medium"] = "high"
    tables_involved: list[str] = Field(..., min_length=2)
    shared_dimension: str | None = None
    directive: str = Field(..., min_length=1)


class ChasmAndFanOutDetector:
    """Deterministic static analyzer for fan-out & multi-fact chasm traps on a resolved join plan."""

    def analyze(
        self,
        resolved_edges: Sequence[RelationshipEdge],
        *,
        table_roles: dict[str, str],
        aggregated_tables: set[str],
        serving_mode: Literal["mdl_sqlglot", "cube_adapter"] = "mdl_sqlglot",
    ) -> list[FanOutGuardWarning]:
        warnings: list[FanOutGuardWarning] = []

        # Build directed N:1 adjacency: src (N-side) -> dst (1-side)
        incoming_n_to_1: dict[str, list[RelationshipEdge]] = {}
        reverse_n_to_1: dict[str, list[str]] = {}
        for e in resolved_edges:
            if e.cardinality == "N:1" and e.source_table != e.target_table:
                incoming_n_to_1.setdefault(e.target_table, []).append(e)
                reverse_n_to_1.setdefault(e.target_table, []).append(e.source_table)

        def collect_branch_facts(branch_root: str) -> set[str]:
            """Traverse upstream N:1 edges from ``branch_root`` to find fact/aggregated sources."""
            visited: set[str] = set()
            stack = [branch_root]
            found: set[str] = set()
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                role = table_roles.get(node, "unknown")
                if node in aggregated_tables or role in ("fact", "unknown"):
                    found.add(node)
                for upstream in reverse_n_to_1.get(node, ()):
                    if upstream not in visited:
                        stack.append(upstream)
            # Prefer leaf/aggregated tables over intermediate snowflake parents
            if any(t in aggregated_tables for t in found):
                return {t for t in found if t in aggregated_tables}
            # Remove bridge tables if actual fact tables exist on the branch
            non_bridge = {t for t in found if table_roles.get(t) != "bridge"}
            return non_bridge or found

        # 1. Direct & Transitive Multi-Fact Chasm Trap
        seen_chasm_keys: set[tuple[str, tuple[str, ...]]] = set()
        for shared_dim, edges_in in incoming_n_to_1.items():
            # Group by distinct incoming branch root table (linear snowflake chain has only 1 branch!)
            branch_roots = sorted({e.source_table for e in edges_in})
            if len(branch_roots) < 2:
                continue

            branch_fact_groups: list[set[str]] = []
            for root in branch_roots:
                branch_facts = collect_branch_facts(root)
                if branch_facts:
                    branch_fact_groups.append(branch_facts)

            if len(branch_fact_groups) >= 2:
                involved = sorted({t for grp in branch_fact_groups for t in grp})
                key = (shared_dim, tuple(involved))
                if key in seen_chasm_keys:
                    continue
                seen_chasm_keys.add(key)

                if serving_mode == "cube_adapter":
                    directive = (
                        f"CHASM TRAP DETECTED: Tables {', '.join(involved)} converge via N:1 branches "
                        f"onto {shared_dim}. Route this multi-fact query through the compiled Cube Core "
                        f"View for automatic symmetric aggregates."
                    )
                else:
                    directive = (
                        f"CHASM TRAP DETECTED: Tables {', '.join(involved)} converge via N:1 branches "
                        f"onto {shared_dim}. Pre-aggregate each fact table in separate CTEs grouped by "
                        f"the {shared_dim} join key before joining."
                    )
                warnings.append(
                    FanOutGuardWarning(
                        kind="chasm_trap",
                        severity="high",
                        tables_involved=involved,
                        shared_dimension=shared_dim,
                        directive=directive,
                    )
                )

        # 2. Direct 1:N Aggregation Fan-Out (aggregating on 1-side joined to N-side)
        if aggregated_tables:
            for e in resolved_edges:
                if (
                    e.cardinality == "N:1"
                    and e.source_table != e.target_table
                    and e.target_table in aggregated_tables
                ):
                    warnings.append(
                        FanOutGuardWarning(
                            kind="one_to_many_fanout",
                            severity="high",
                            tables_involved=[e.target_table, e.source_table],
                            shared_dimension=e.target_table,
                            directive=(
                                f"1:N FAN-OUT RISK: Aggregating {e.target_table} (1-side) while joined "
                                f"to {e.source_table} (N-side) multiplies rows. Pre-aggregate "
                                f"{e.source_table} in a CTE or aggregate {e.target_table} before joining."
                            ),
                        )
                    )

        # 3. M:N Bridge Fan-Out (aggregating either side connected through a bridge table)
        bridge_edges_by_bridge: dict[str, list[RelationshipEdge]] = {}
        for e in resolved_edges:
            if table_roles.get(e.source_table) == "bridge":
                bridge_edges_by_bridge.setdefault(e.source_table, []).append(e)
        for bridge_tbl, b_edges in bridge_edges_by_bridge.items():
            endpoints = sorted({e.target_table for e in b_edges})
            if len(endpoints) >= 2 and any(ep in aggregated_tables for ep in endpoints):
                warnings.append(
                    FanOutGuardWarning(
                        kind="bridge_mn_fanout",
                        severity="medium",
                        tables_involved=[bridge_tbl, *endpoints],
                        shared_dimension=bridge_tbl,
                        directive=(
                            f"M:N BRIDGE FAN-OUT RISK: Traversing bridge table {bridge_tbl} between "
                            f"{', '.join(endpoints)} can duplicate aggregated metrics. Deduplicate or "
                            f"pre-aggregate before crossing the M:N bridge."
                        ),
                    )
                )

        return warnings


__all__ = [
    "FanOutGuardWarning",
    "ChasmAndFanOutDetector",
]
