"""Budgeted Live Database Profiler & PII/Enum Signal Extractor.

Generates dialect-safe, read-only catalog & TABLESAMPLE queries (zero full-table
COUNT(*) scans) and adapts any DB-API / psycopg cursor to the LiveSampleProvider
protocol consumed by PKFKInferenceEngine.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Optional

from .pk_fk_engine import BloomFilter
from .schema_ir import ColumnIR, ColumnStats, EnumValueStat, TableIR, TypeFamily

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
    "ssn": re.compile(r"^\d{3}-\d{2}-\d{4}$"),
    "phone": re.compile(r"^\+?[0-9\-\s()]{9,18}$"),
    "iban": re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$"),
}

PII_COL_NAME_HINTS: dict[str, tuple[str, ...]] = {
    "email": ("email", "e_mail"),
    "ssn": ("ssn", "social_security", "tax_id", "tin", "pan_number"),
    "phone": ("phone", "mobile", "tel_no", "telephone"),
    "iban": ("iban", "bank_account", "routing_number"),
}


def detect_pii_signal(col_name: str, sample_values: list[Any]) -> Optional[str]:
    """Deterministically flag likely PII columns from name hints + sampled values."""
    lower = col_name.lower()
    str_samples = [str(v).strip() for v in sample_values if v is not None and str(v).strip()][:50]

    for pii_kind, regex in PII_PATTERNS.items():
        if str_samples:
            hits = sum(1 for s in str_samples if regex.match(s))
            if hits / len(str_samples) >= 0.70:
                return pii_kind

    for pii_kind, keywords in PII_COL_NAME_HINTS.items():
        if any(k in lower for k in keywords):
            return pii_kind
    return None


@dataclass
class ProfilerBudget:
    max_sample_rows: int = 50_000
    per_table_timeout_ms: int = 3_000
    enum_ndv_cap: int = 50
    ind_sample_limit: int = 1_000


class DialectSampleSQLBuilder:
    """Builds safe, bounded read-only sampling & catalog queries across all mainstream RDBMS."""

    @staticmethod
    def quote_fqn(fqn: str, dialect: str) -> str:
        from .dialects import DialectRegistry

        return DialectRegistry.get(dialect).quote_fqn(fqn)

    @staticmethod
    def quote_ident(col: str, dialect: str) -> str:
        from .dialects import DialectRegistry

        return DialectRegistry.get(dialect).quote_ident(col)

    @classmethod
    def build_row_estimate_sql(cls, dialect: str, schema_name: Optional[str] = None) -> str:
        from .dialects import DialectRegistry

        return DialectRegistry.build_row_estimate_sql(dialect, schema_name=schema_name)

    @classmethod
    def build_sample_query(
        cls,
        dialect: str,
        table_fqn: str,
        columns: list[str],
        est_rows: Optional[int],
        max_rows: int = 50_000,
    ) -> str:
        from .dialects import DialectRegistry

        return DialectRegistry.build_sample_query(
            dialect=dialect,
            table_fqn=table_fqn,
            columns=columns,
            est_rows=est_rows,
            max_rows=max_rows,
        )

    @classmethod
    def build_distinct_sample_sql(
        cls,
        dialect: str,
        table_fqn: str,
        columns: tuple[str, ...],
        predicate: Optional[tuple[str, str]] = None,
        limit: int = 1_000,
    ) -> tuple[str, list[Any]]:
        from .dialects import DialectRegistry

        return DialectRegistry.build_distinct_sample_sql(
            dialect=dialect,
            table_fqn=table_fqn,
            columns=columns,
            predicate=predicate,
            limit=limit,
        )


def compute_column_stats_from_rows(
    col: ColumnIR,
    rows: list[dict[str, Any]],
    enum_ndv_cap: int = 50,
) -> ColumnStats:
    """Compute null_ratio, approx_ndv, min/max, enum values & PII hint from sampled rows."""
    total = len(rows)
    if total == 0:
        return ColumnStats()

    values = [r.get(col.name) for r in rows]
    non_null = [v for v in values if v is not None]
    null_ratio = round((total - len(non_null)) / total, 4)

    freq_map: dict[Any, int] = {}
    for v in non_null:
        freq_map[v] = freq_map.get(v, 0) + 1

    approx_ndv = len(freq_map)
    min_val: Any = None
    max_val: Any = None
    avg_len: Optional[float] = None

    if non_null:
        if col.type_family in (TypeFamily.INT, TypeFamily.FLOAT, TypeFamily.DECIMAL, TypeFamily.DATE, TypeFamily.TIMESTAMP):
            try:
                min_val = min(non_null)
                max_val = max(non_null)
            except TypeError:
                pass
        if col.type_family in (TypeFamily.STRING, TypeFamily.UUID):
            lengths = [len(str(v)) for v in non_null]
            avg_len = round(sum(lengths) / len(lengths), 2)

    enum_values: list[EnumValueStat] = []
    if (
        non_null
        and approx_ndv <= enum_ndv_cap
        and col.type_family in (TypeFamily.STRING, TypeFamily.INT)
        and not col.name.lower().endswith(("_id", "_uuid", "id"))
    ):
        top_items = sorted(freq_map.items(), key=lambda kv: (-kv[1], str(kv[0])))[:enum_ndv_cap]
        enum_values = [
            EnumValueStat(val=str(k), freq=round(cnt / len(non_null), 4))
            for k, cnt in top_items
        ]

    pii_hint = detect_pii_signal(col.name, list(freq_map.keys())[:50])
    sample_vals = list(freq_map.keys())[:1000]

    return ColumnStats(
        null_ratio=null_ratio,
        approx_ndv=approx_ndv,
        min_val=min_val,
        max_val=max_val,
        avg_length=avg_len,
        sample_values=sample_vals,
        enum_values=enum_values,
        pii_candidate=pii_hint,
    )


class DBAdapterSampleProvider:
    """Bridges a read-only SQL query executor callable `(sql, params) -> list[tuple]`
    to the LiveSampleProvider protocol for Stage 3 Bloom/IND verification.
    """

    def __init__(
        self,
        dialect: str,
        execute_read_only: Callable[[str, list[Any]], list[tuple[Any, ...]]],
        budget: Optional[ProfilerBudget] = None,
    ):
        self.dialect = dialect
        self.execute_read_only = execute_read_only
        self.budget = budget or ProfilerBudget()

    def get_column_sample(
        self,
        table_fqn: str,
        columns: tuple[str, ...],
        predicate: Optional[tuple[str, str]] = None,
        limit: int = 1000,
    ) -> list[Any]:
        sql, params = DialectSampleSQLBuilder.build_distinct_sample_sql(
            dialect=self.dialect,
            table_fqn=table_fqn,
            columns=columns,
            predicate=predicate,
            limit=min(limit, self.budget.ind_sample_limit),
        )
        rows = self.execute_read_only(sql, params)
        if len(columns) == 1:
            return [r[0] for r in rows if r and r[0] is not None]
        return [tuple(r) for r in rows if r and all(v is not None for v in r)]

    def get_pk_bloom_or_set(
        self, table_fqn: str, pk_columns: tuple[str, ...]
    ) -> Optional[BloomFilter]:
        sql, params = DialectSampleSQLBuilder.build_distinct_sample_sql(
            dialect=self.dialect,
            table_fqn=table_fqn,
            columns=pk_columns,
            predicate=None,
            limit=self.budget.max_sample_rows,
        )
        rows = self.execute_read_only(sql, params)
        if not rows:
            return None
        bf = BloomFilter(max(len(rows), 64), false_positive_rate=0.01)
        for r in rows:
            bf.add(r[0] if len(pk_columns) == 1 else tuple(r))
        return bf
