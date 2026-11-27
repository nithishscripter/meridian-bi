"""Universal Mainstream RDBMS & Cloud Warehouse Dialect Registry.

Supports:
  - PostgreSQL (`postgres`, `postgresql`)
  - MySQL (`mysql`)
  - MariaDB (`mariadb`)
  - Oracle Database (`oracle`)
  - Microsoft SQL Server / T-SQL (`mssql`, `tsql`, `sqlserver`)
  - SQLite (`sqlite`, `sqlite3`)
  - Snowflake (`snowflake`)
  - Google BigQuery (`bigquery`)
  - ClickHouse (`clickhouse`)
  - DuckDB (`duckdb`)
  - Amazon Redshift (`redshift`)

Provides deterministic identifier quoting, parameterized bind syntax,
zero-COUNT(*) catalog row estimates, bounded sampling SQL, dialect-native
date truncation, statement timeout directives, and pre-flight EXPLAIN cost SQL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional


PlaceholderStyle = Literal["pyformat", "qmark", "oracle_num", "at_named"]


@dataclass(frozen=True)
class DialectProfile:
    canonical_name: str
    aliases: tuple[str, ...]
    open_quote: str
    close_quote: str
    placeholder_style: PlaceholderStyle
    default_schema: Optional[str]
    supports_tablesample: bool
    supports_fetch_first: bool
    supports_top: bool
    explain_prefix: str
    timeout_directive_template: str

    def quote_ident(self, ident: str) -> str:
        clean = ident.strip().strip('"`[]')
        return f"{self.open_quote}{clean}{self.close_quote}"

    def quote_fqn(self, fqn: str) -> str:
        parts = [p.strip().strip('"`[]') for p in fqn.split(".") if p.strip()]
        return ".".join(self.quote_ident(p) for p in parts)

    def placeholder(self, index: int = 1) -> str:
        if self.placeholder_style == "qmark":
            return "?"
        if self.placeholder_style == "oracle_num":
            return f":p{index}"
        if self.placeholder_style == "at_named":
            return f"@p{index}"
        return "%s"


DIALECT_PROFILES: dict[str, DialectProfile] = {
    "postgres": DialectProfile(
        canonical_name="postgres",
        aliases=("postgres", "postgresql", "pg", "redshift", "cockroachdb"),
        open_quote='"',
        close_quote='"',
        placeholder_style="pyformat",
        default_schema="public",
        supports_tablesample=True,
        supports_fetch_first=True,
        supports_top=False,
        explain_prefix="EXPLAIN (FORMAT JSON)",
        timeout_directive_template="SET LOCAL statement_timeout = '{timeout_ms}ms';",
    ),
    "mysql": DialectProfile(
        canonical_name="mysql",
        aliases=("mysql",),
        open_quote="`",
        close_quote="`",
        placeholder_style="pyformat",
        default_schema=None,
        supports_tablesample=False,
        supports_fetch_first=False,
        supports_top=False,
        explain_prefix="EXPLAIN FORMAT=JSON",
        timeout_directive_template="SET SESSION max_execution_time = {timeout_ms};",
    ),
    "mariadb": DialectProfile(
        canonical_name="mariadb",
        aliases=("mariadb", "maria"),
        open_quote="`",
        close_quote="`",
        placeholder_style="pyformat",
        default_schema=None,
        supports_tablesample=False,
        supports_fetch_first=False,
        supports_top=False,
        explain_prefix="EXPLAIN FORMAT=JSON",
        timeout_directive_template="SET SESSION max_statement_time = {timeout_sec};",
    ),
    "oracle": DialectProfile(
        canonical_name="oracle",
        aliases=("oracle", "oracledb", "plsql"),
        open_quote='"',
        close_quote='"',
        placeholder_style="oracle_num",
        default_schema=None,
        supports_tablesample=True,
        supports_fetch_first=True,
        supports_top=False,
        explain_prefix="EXPLAIN PLAN FOR",
        timeout_directive_template="-- Enforce via Oracle Resource Manager MAX_EST_EXEC_TIME={timeout_sec}s",
    ),
    "mssql": DialectProfile(
        canonical_name="mssql",
        aliases=("mssql", "tsql", "sqlserver", "sql_server"),
        open_quote="[",
        close_quote="]",
        placeholder_style="qmark",
        default_schema="dbo",
        supports_tablesample=True,
        supports_fetch_first=False,
        supports_top=True,
        explain_prefix="SET SHOWPLAN_XML ON;",
        timeout_directive_template="SET LOCK_TIMEOUT {timeout_ms};",
    ),
    "sqlite": DialectProfile(
        canonical_name="sqlite",
        aliases=("sqlite", "sqlite3"),
        open_quote='"',
        close_quote='"',
        placeholder_style="qmark",
        default_schema="main",
        supports_tablesample=False,
        supports_fetch_first=False,
        supports_top=False,
        explain_prefix="EXPLAIN QUERY PLAN",
        timeout_directive_template="PRAGMA busy_timeout = {timeout_ms};",
    ),
    "snowflake": DialectProfile(
        canonical_name="snowflake",
        aliases=("snowflake",),
        open_quote='"',
        close_quote='"',
        placeholder_style="pyformat",
        default_schema="PUBLIC",
        supports_tablesample=True,
        supports_fetch_first=False,
        supports_top=False,
        explain_prefix="EXPLAIN USING JSON",
        timeout_directive_template="ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = {timeout_sec};",
    ),
    "bigquery": DialectProfile(
        canonical_name="bigquery",
        aliases=("bigquery", "bq"),
        open_quote="`",
        close_quote="`",
        placeholder_style="at_named",
        default_schema=None,
        supports_tablesample=True,
        supports_fetch_first=False,
        supports_top=False,
        explain_prefix="-- BigQuery Job dryRun=True (totalBytesProcessed)",
        timeout_directive_template="-- BigQuery jobTimeoutMs={timeout_ms}",
    ),
    "clickhouse": DialectProfile(
        canonical_name="clickhouse",
        aliases=("clickhouse", "ch"),
        open_quote="`",
        close_quote="`",
        placeholder_style="pyformat",
        default_schema="default",
        supports_tablesample=True,
        supports_fetch_first=False,
        supports_top=False,
        explain_prefix="EXPLAIN ESTIMATE",
        timeout_directive_template="SET max_execution_time = {timeout_sec};",
    ),
    "duckdb": DialectProfile(
        canonical_name="duckdb",
        aliases=("duckdb",),
        open_quote='"',
        close_quote='"',
        placeholder_style="qmark",
        default_schema="main",
        supports_tablesample=True,
        supports_fetch_first=False,
        supports_top=False,
        explain_prefix="EXPLAIN (FORMAT JSON)",
        timeout_directive_template="-- DuckDB interrupt timeout {timeout_ms}ms",
    ),
}


class DialectRegistry:
    """Resolves any RDBMS/warehouse dialect alias and builds dialect-safe SQL."""

    _ALIAS_INDEX: dict[str, DialectProfile] = {
        alias: profile
        for profile in DIALECT_PROFILES.values()
        for alias in profile.aliases
    }

    @classmethod
    def get(cls, dialect: str) -> DialectProfile:
        key = dialect.strip().lower()
        if key not in cls._ALIAS_INDEX:
            raise ValueError(
                f"Unsupported dialect '{dialect}'. Supported: {sorted(DIALECT_PROFILES.keys())}"
            )
        return cls._ALIAS_INDEX[key]

    @classmethod
    def supported_dialects(cls) -> list[str]:
        return sorted(DIALECT_PROFILES.keys())

    @classmethod
    def build_row_estimate_sql(cls, dialect: str, schema_name: Optional[str] = None) -> str:
        """Zero full-table COUNT(*) catalog row estimate SQL for every major RDBMS."""
        p = cls.get(dialect)
        d = p.canonical_name
        schema = schema_name or p.default_schema or "public"

        if d == "postgres":
            return (
                "SELECT n.nspname || '.' || c.relname AS fqn, GREATEST(c.reltuples::bigint, 0) AS est_rows "
                "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                f"WHERE c.relkind IN ('r', 'p', 'm') AND n.nspname = '{schema}';"
            )
        if d in ("mysql", "mariadb"):
            return (
                "SELECT CONCAT(TABLE_SCHEMA, '.', TABLE_NAME) AS fqn, COALESCE(TABLE_ROWS, 0) AS est_rows "
                f"FROM information_schema.TABLES WHERE TABLE_SCHEMA = '{schema}' AND TABLE_TYPE = 'BASE TABLE';"
            )
        if d == "oracle":
            return (
                "SELECT OWNER || '.' || TABLE_NAME AS fqn, COALESCE(NUM_ROWS, 0) AS est_rows "
                f"FROM ALL_TABLES WHERE OWNER = UPPER('{schema}');"
            )
        if d == "mssql":
            return (
                "SELECT s.name + '.' + t.name AS fqn, SUM(p.row_count) AS est_rows "
                "FROM sys.tables t JOIN sys.schemas s ON t.schema_id = s.schema_id "
                "JOIN sys.dm_db_partition_stats p ON t.object_id = p.object_id AND p.index_id IN (0, 1) "
                f"WHERE s.name = '{schema}' GROUP BY s.name, t.name;"
            )
        if d == "sqlite":
            return (
                "SELECT name AS fqn, COALESCE((SELECT CAST(stat AS INTEGER) FROM sqlite_stat1 "
                "WHERE tbl = m.name LIMIT 1), 0) AS est_rows "
                "FROM sqlite_master m WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            )
        if d == "snowflake":
            return (
                "SELECT TABLE_SCHEMA || '.' || TABLE_NAME AS fqn, COALESCE(ROW_COUNT, 0) AS est_rows "
                f"FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_SCHEMA = UPPER('{schema}');"
            )
        if d == "bigquery":
            return (
                f"SELECT CONCAT(table_schema, '.', table_name) AS fqn, total_rows AS est_rows "
                f"FROM `{schema}`.INFORMATION_SCHEMA.TABLE_STORAGE;"
            )
        if d == "clickhouse":
            return (
                "SELECT concat(database, '.', name) AS fqn, coalesce(total_rows, 0) AS est_rows "
                f"FROM system.tables WHERE database = '{schema}';"
            )
        # DuckDB fallback
        return (
            "SELECT schema_name || '.' || table_name AS fqn, estimated_size AS est_rows "
            f"FROM duckdb_tables() WHERE schema_name = '{schema}';"
        )

    @classmethod
    def build_sample_query(
        cls,
        dialect: str,
        table_fqn: str,
        columns: list[str],
        est_rows: Optional[int],
        max_rows: int = 50_000,
    ) -> str:
        """Dialect-native bounded sample query preventing full-table scans."""
        p = cls.get(dialect)
        d = p.canonical_name
        q_tbl = p.quote_fqn(table_fqn)
        q_cols = ", ".join(p.quote_ident(c) for c in columns)
        pct = (
            max(0.1, min(100.0, round((max_rows / est_rows) * 100.0, 2)))
            if est_rows and est_rows > max_rows
            else None
        )

        if d == "oracle":
            sample_clause = f" SAMPLE({pct})" if pct is not None else ""
            return f"SELECT {q_cols} FROM {q_tbl}{sample_clause} FETCH FIRST {int(max_rows)} ROWS ONLY"

        if d == "mssql":
            sample_clause = f" TABLESAMPLE ({int(max_rows)} ROWS)" if pct is not None else ""
            return f"SELECT TOP ({int(max_rows)}) {q_cols} FROM {q_tbl}{sample_clause};"

        if d == "mysql":
            return f"SELECT /*+ MAX_EXECUTION_TIME(3000) */ {q_cols} FROM {q_tbl} LIMIT {int(max_rows)};"

        if d == "mariadb":
            return f"SET STATEMENT max_statement_time=3 FOR SELECT {q_cols} FROM {q_tbl} LIMIT {int(max_rows)};"

        if d == "bigquery":
            sample_clause = f" TABLESAMPLE SYSTEM ({pct} PERCENT)" if pct is not None else ""
            return f"SELECT {q_cols} FROM {q_tbl}{sample_clause} LIMIT {int(max_rows)};"

        if d in ("postgres", "snowflake"):
            sample_clause = f" TABLESAMPLE SYSTEM ({pct})" if pct is not None else ""
            return f"SELECT {q_cols} FROM {q_tbl}{sample_clause} LIMIT {int(max_rows)};"

        if d == "clickhouse":
            sample_frac = round(pct / 100.0, 4) if pct is not None else None
            sample_clause = f" SAMPLE {sample_frac}" if sample_frac is not None else ""
            return f"SELECT {q_cols} FROM {q_tbl}{sample_clause} LIMIT {int(max_rows)} SETTINGS max_execution_time=3;"

        # SQLite / DuckDB
        return f"SELECT {q_cols} FROM {q_tbl} LIMIT {int(max_rows)};"

    @classmethod
    def build_distinct_sample_sql(
        cls,
        dialect: str,
        table_fqn: str,
        columns: tuple[str, ...],
        predicate: Optional[tuple[str, str]] = None,
        limit: int = 1_000,
    ) -> tuple[str, list[Any]]:
        """Parameterized SELECT DISTINCT sample query for Stage 3 IND testing."""
        p = cls.get(dialect)
        d = p.canonical_name
        q_tbl = p.quote_fqn(table_fqn)
        q_cols = ", ".join(p.quote_ident(c) for c in columns)

        where_parts = [f"{p.quote_ident(c)} IS NOT NULL" for c in columns]
        params: list[Any] = []
        if predicate is not None:
            pcol, pval = predicate
            where_parts.append(f"{p.quote_ident(pcol)} = {p.placeholder(1)}")
            params.append(pval)
        where_sql = " AND ".join(where_parts)

        if d == "oracle":
            sql = f"SELECT DISTINCT {q_cols} FROM {q_tbl} WHERE {where_sql} FETCH FIRST {int(limit)} ROWS ONLY"
        elif d == "mssql":
            sql = f"SELECT DISTINCT TOP ({int(limit)}) {q_cols} FROM {q_tbl} WHERE {where_sql};"
        else:
            sql = f"SELECT DISTINCT {q_cols} FROM {q_tbl} WHERE {where_sql} LIMIT {int(limit)};"
        return sql, params

    @classmethod
    def build_date_trunc_expr(
        cls,
        dialect: str,
        col_expr: str,
        grain: Literal["day", "week", "month", "quarter", "year"],
        tz_name: str = "UTC",
    ) -> str:
        """Dialect-accurate date truncation expression with timezone awareness."""
        d = cls.get(dialect).canonical_name
        if d == "postgres":
            return f"DATE_TRUNC('{grain}', {col_expr} AT TIME ZONE '{tz_name}')"
        if d in ("mysql", "mariadb"):
            conv = f"CONVERT_TZ({col_expr}, 'UTC', '{tz_name}')" if tz_name != "UTC" else col_expr
            if grain == "day":
                return f"DATE({conv})"
            if grain == "week":
                return f"DATE_SUB(DATE({conv}), INTERVAL WEEKDAY({conv}) DAY)"
            if grain == "month":
                return f"DATE_FORMAT({conv}, '%Y-%m-01')"
            if grain == "quarter":
                return f"MAKEDATE(YEAR({conv}), 1) + INTERVAL (QUARTER({conv}) - 1) QUARTER"
            return f"DATE_FORMAT({conv}, '%Y-01-01')"
        if d == "oracle":
            fmt_map = {"day": "DD", "week": "IW", "month": "MM", "quarter": "Q", "year": "YYYY"}
            return f"TRUNC(CAST({col_expr} AT TIME ZONE '{tz_name}' AS DATE), '{fmt_map[grain]}')"
        if d == "mssql":
            return f"DATETRUNC({grain}, {col_expr} AT TIME ZONE '{tz_name}')"
        if d == "snowflake":
            return f"DATE_TRUNC('{grain}', CONVERT_TIMEZONE('{tz_name}', {col_expr}))"
        if d == "bigquery":
            return f"DATE_TRUNC(DATE({col_expr}, '{tz_name}'), {grain.upper()})"
        if d == "clickhouse":
            return f"dateTrunc('{grain}', toTimeZone({col_expr}, '{tz_name}'))"
        if d == "sqlite":
            if grain == "day":
                return f"DATE({col_expr})"
            if grain == "month":
                return f"STRFTIME('%Y-%m-01', {col_expr})"
            if grain == "year":
                return f"STRFTIME('%Y-01-01', {col_expr})"
            return f"DATE({col_expr}, 'weekday 0', '-6 days')"
        return f"DATE_TRUNC('{grain}', {col_expr})"

    @classmethod
    def build_timeout_directive(cls, dialect: str, timeout_ms: int = 15_000) -> str:
        p = cls.get(dialect)
        return p.timeout_directive_template.format(
            timeout_ms=int(timeout_ms),
            timeout_sec=max(1, int(round(timeout_ms / 1000.0))),
        )
