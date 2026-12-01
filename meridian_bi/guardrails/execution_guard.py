"""Dialect Pre-Flight Cost Dry-Runs & Empty-Result Diagnostic Analyzer (M3.5)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from meridian_bi.engine.dialects import DialectRegistry
from meridian_bi.engine.schema_ir import CanonicalSchemaIR, ColumnIR
from meridian_bi.retrieval.hybrid_index import trigram_similarity


@dataclass(frozen=True)
class CostDryRunResult:
    dialect: str
    passed: bool
    dry_run_sql: Optional[str]
    estimated_bytes: int
    estimated_cost: float
    max_scan_bytes: int
    reason: str


class DialectCostDryRunner:
    """Runs dialect-specific pre-flight cost checks before executing queries."""

    def __init__(
        self,
        max_scan_bytes: int = 2 * 1024 * 1024 * 1024,  # 2 GB
        max_explain_cost: float = 1_000_000.0,
    ) -> None:
        self.max_scan_bytes = max_scan_bytes
        self.max_explain_cost = max_explain_cost

    def build_dry_run_command(self, sql: str, dialect: str) -> dict[str, Any]:
        d = DialectRegistry.get(dialect).canonical_name
        if d == "bigquery":
            return {
                "mode": "bigquery_dry_run_api",
                "dryRun": True,
                "maximumBytesBilled": self.max_scan_bytes,
                "sql": sql,
            }
        if d == "postgres":
            return {"mode": "explain", "sql": f"EXPLAIN (FORMAT JSON) {sql}"}
        if d == "sqlite":
            return {"mode": "explain", "sql": f"EXPLAIN QUERY PLAN {sql}"}
        return {"mode": "explain", "sql": f"EXPLAIN {sql}"}

    def check(
        self,
        sql: str,
        dialect: str,
        schema_ir: CanonicalSchemaIR,
        tables_referenced: tuple[str, ...],
        explain_fn: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
    ) -> CostDryRunResult:
        d = DialectRegistry.get(dialect).canonical_name
        cmd = self.build_dry_run_command(sql, d)

        if explain_fn is not None:
            info = explain_fn(sql, cmd)
            est_bytes = int(info.get("estimated_bytes", 0))
            est_cost = float(info.get("estimated_cost", 0.0))
            if est_bytes > self.max_scan_bytes:
                return CostDryRunResult(
                    dialect=d,
                    passed=False,
                    dry_run_sql=cmd.get("sql"),
                    estimated_bytes=est_bytes,
                    estimated_cost=est_cost,
                    max_scan_bytes=self.max_scan_bytes,
                    reason=(
                        f"Estimated scan {est_bytes:,} bytes exceeds "
                        f"maximumBytesBilled ({self.max_scan_bytes:,} bytes). Add a narrower date or partition filter."
                    ),
                )
            if est_cost > self.max_explain_cost:
                return CostDryRunResult(
                    dialect=d,
                    passed=False,
                    dry_run_sql=cmd.get("sql"),
                    estimated_bytes=est_bytes,
                    estimated_cost=est_cost,
                    max_scan_bytes=self.max_scan_bytes,
                    reason=(
                        f"EXPLAIN cost {est_cost:,.1f} exceeds ceiling "
                        f"({self.max_explain_cost:,.1f})."
                    ),
                )
            return CostDryRunResult(
                dialect=d,
                passed=True,
                dry_run_sql=cmd.get("sql"),
                estimated_bytes=est_bytes,
                estimated_cost=est_cost,
                max_scan_bytes=self.max_scan_bytes,
                reason="Pre-flight cost dry-run passed.",
            )

        # Deterministic offline estimate based on referenced table row counts
        total_rows = 0
        for fqn in tables_referenced:
            tbl = schema_ir.get_table(fqn)
            if tbl is not None:
                total_rows += max(1, tbl.est_rows or 1000)
        est_bytes = total_rows * 256
        passed = est_bytes <= self.max_scan_bytes
        return CostDryRunResult(
            dialect=d,
            passed=passed,
            dry_run_sql=cmd.get("sql"),
            estimated_bytes=est_bytes,
            estimated_cost=float(total_rows),
            max_scan_bytes=self.max_scan_bytes,
            reason=(
                "Pre-flight cost dry-run passed."
                if passed
                else f"Estimated scan {est_bytes:,} bytes exceeds ceiling ({self.max_scan_bytes:,})."
            ),
        )


@dataclass(frozen=True)
class EmptyResultDiagnostic:
    has_diagnostic: bool
    summary: str
    predicate_findings: tuple[str, ...] = ()


_EQ_PRED_RE = re.compile(
    r"(?:([a-zA-Z_][a-zA-Z0-9_]*)\.)?([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*'([^']*)'",
    re.IGNORECASE,
)
_RANGE_PRED_RE = re.compile(
    r"(?:([a-zA-Z_][a-zA-Z0-9_]*)\.)?([a-zA-Z_][a-zA-Z0-9_]*)\s*(>=|>|<=|<)\s*'([^']*)'",
    re.IGNORECASE,
)


class EmptyResultDiagnosticAnalyzer:
    """Inspects WHERE predicates when a valid query returns 0 rows."""

    def analyze(
        self,
        sql: str,
        schema_ir: CanonicalSchemaIR,
        tables_referenced: tuple[str, ...],
        enum_values_by_col: Optional[dict[str, list[str]]] = None,
    ) -> EmptyResultDiagnostic:
        findings: list[str] = []
        col_index: dict[str, list[tuple[str, ColumnIR]]] = {}
        for fqn in tables_referenced:
            tbl = schema_ir.get_table(fqn)
            if tbl is None:
                continue
            for col in tbl.columns:
                col_index.setdefault(col.name.lower(), []).append((tbl.fqn, col))

        enums = {k.lower(): v for k, v in (enum_values_by_col or {}).items()}

        for m in _EQ_PRED_RE.finditer(sql):
            qual, col_name, literal = m.group(1), m.group(2).lower(), m.group(3)
            candidates = col_index.get(col_name, [])
            for tbl_fqn, col in candidates:
                if qual and not (
                    tbl_fqn.lower().endswith(qual.lower())
                    or tbl_fqn.split(".")[-1].lower() == qual.lower()
                ):
                    continue
                known = list(enums.get(f"{tbl_fqn}.{col_name}".lower()) or col.check_enum_values)
                if not known and col.stats is not None:
                    known = [ev.val for ev in col.stats.enum_values] or [
                        str(v) for v in col.stats.sample_values
                    ]
                if known and literal not in known:
                    ranked = sorted(
                        known,
                        key=lambda v: trigram_similarity(literal, str(v)),
                        reverse=True,
                    )
                    findings.append(
                        f"Filter {tbl_fqn}.{col.name} = '{literal}' matched 0 known enum values; "
                        f"closest values: {ranked[:3]}."
                    )

        for m in _RANGE_PRED_RE.finditer(sql):
            qual, col_name, op, bound = m.group(1), m.group(2).lower(), m.group(3), m.group(4)
            candidates = col_index.get(col_name, [])
            for tbl_fqn, col in candidates:
                if qual and not (
                    tbl_fqn.lower().endswith(qual.lower())
                    or tbl_fqn.split(".")[-1].lower() == qual.lower()
                ):
                    continue
                col_min = col.stats.min_val if col.stats is not None else None
                col_max = col.stats.max_val if col.stats is not None else None
                if op in (">", ">=") and col_max is not None and str(bound) > str(col_max):
                    findings.append(
                        f"Filter {tbl_fqn}.{col.name} {op} '{bound}' is after latest observed data ('{col_max}')."
                    )
                elif op in ("<", "<=") and col_min is not None and str(bound) < str(col_min):
                    findings.append(
                        f"Filter {tbl_fqn}.{col.name} {op} '{bound}' is before earliest observed data ('{col_min}')."
                    )

        if not findings:
            return EmptyResultDiagnostic(
                has_diagnostic=False,
                summary="Query executed cleanly and returned 0 rows (no out-of-range or unknown enum predicates detected).",
                predicate_findings=(),
            )
        return EmptyResultDiagnostic(
            has_diagnostic=True,
            summary="0 rows returned: " + " ".join(findings),
            predicate_findings=tuple(findings),
        )
