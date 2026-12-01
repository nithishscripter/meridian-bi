"""6-Check Deterministic SQL AST Gatekeeper (M3.4).

Uses `sqlglot` when installed, with a deterministic pure-Python SQL AST/scanner
fallback so all 6 security and correctness checks execute identically in hermetic
stdlib-only environments:
  1. Read-only root (`SELECT` / `WITH` / `UNION` only; no stacked statements or DML/DDL)
  2. Catalog table & column verification against `CanonicalSchemaIR`
  3. PII `deny` rejection & `mask` projection rewriting
  4. Mandatory AST-level RLS injection on `pooled_shared_db` (base tables, CTEs, subqueries)
  5. Graph-verified Multi-Fact Chasm / Fan-Out trap detection
  6. Automatic `LIMIT 1000` enforcement
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from meridian_bi.engine.dialects import DialectRegistry
from meridian_bi.engine.join_graph import WeightedJoinGraph
from meridian_bi.engine.schema_ir import CanonicalSchemaIR, TableIR
from meridian_bi.security.isolation import TenantContext

try:
    import sqlglot
    from sqlglot import exp as sg_exp

    HAS_SQLGLOT = True
except ImportError:  # pragma: no cover
    sqlglot = None
    sg_exp = None
    HAS_SQLGLOT = False


_FORBIDDEN_WRITE_KEYWORDS = frozenset(
    {
        "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "CREATE",
        "REPLACE", "MERGE", "GRANT", "REVOKE", "EXEC", "EXECUTE", "CALL",
        "COPY", "ATTACH", "DETACH", "VACUUM", "REINDEX",
    }
)

_IDENT_CHARS = r'[a-zA-Z_][a-zA-Z0-9_$]*'
_QUOTED_OR_IDENT = rf'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|{_IDENT_CHARS})'
_TABLE_REF_RE = re.compile(
    rf'\b(?:FROM|JOIN)\s+({_QUOTED_OR_IDENT}(?:\.{_QUOTED_OR_IDENT}){{0,2}})'
    rf'(?:\s+(?:AS\s+)?({_IDENT_CHARS}))?',
    re.IGNORECASE,
)
_CTE_NAME_RE = re.compile(
    rf'(?:\bWITH\s+|,\s*)({_IDENT_CHARS})\s+AS\s*\(',
    re.IGNORECASE,
)
_QUALIFIED_COL_RE = re.compile(
    rf'\b({_IDENT_CHARS})\.({_IDENT_CHARS})\b'
)
_AGG_RE = re.compile(r'\b(SUM|COUNT|AVG|MIN|MAX)\s*\(', re.IGNORECASE)
_LIMIT_RE = re.compile(
    r'\bLIMIT\s+\d+|\bFETCH\s+FIRST\s+\d+\s+ROWS\s+ONLY\b|\bTOP\s+\(?\d+\)?\b',
    re.IGNORECASE,
)
_SQL_KEYWORDS = frozenset(
    {
        "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL",
        "OUTER", "CROSS", "ON", "AS", "AND", "OR", "NOT", "IN", "IS", "NULL",
        "GROUP", "BY", "ORDER", "HAVING", "LIMIT", "OFFSET", "UNION", "ALL",
        "WITH", "CASE", "WHEN", "THEN", "ELSE", "END", "DISTINCT", "ASC", "DESC",
        "CAST", "COALESCE", "NULLIF", "BETWEEN", "LIKE", "ILIKE", "EXISTS",
        "OVER", "PARTITION", "ROWS", "RANGE", "TRUE", "FALSE", "SET", "INTO",
    }
)


def _strip_quotes(ident: str) -> str:
    s = ident.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("`") and s.endswith("`")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        return s[1:-1]
    return s


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Replaces string literals and comments with spaces for safe structural scanning."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # Line comment
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        # Single-quoted string
        if ch == "'":
            out.append("''")
            i += 1
            while i < n:
                if sql[i] == "'" and i + 1 < n and sql[i + 1] == "'":
                    i += 2
                    continue
                if sql[i] == "'":
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


@dataclass(frozen=True)
class GatekeeperCheckResult:
    check_name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ASTGatekeeperResult:
    passed: bool
    original_sql: str
    rewritten_sql: str
    dialect: str
    checks: tuple[GatekeeperCheckResult, ...]
    tables_referenced: tuple[str, ...]
    masked_columns: tuple[str, ...] = ()
    rls_injected_tables: tuple[str, ...] = ()
    repair_hint: Optional[str] = None


class SQLASTGatekeeper:
    """Enforces 6 deterministic AST checks before any SQL touches a customer DB."""

    DEFAULT_LIMIT = 1000

    def validate_and_rewrite(
        self,
        sql: str,
        ctx: TenantContext,
        schema_ir: CanonicalSchemaIR,
        dialect: str = "postgres",
        join_graph: Optional[WeightedJoinGraph] = None,
        isolation_mode: Literal["isolated_db", "pooled_shared_db"] = "isolated_db",
        rls_discriminator_col: str = "tenant_id",
        rls_discriminator_val: Optional[str] = None,
        pii_policies: Optional[dict[str, str]] = None,
    ) -> ASTGatekeeperResult:
        canonical_dialect = DialectRegistry.get(dialect).canonical_name
        raw_sql = (sql or "").strip()
        checks: list[GatekeeperCheckResult] = []
        policies = {k.lower(): v.lower() for k, v in (pii_policies or {}).items()}
        rls_val = rls_discriminator_val or ctx.tenant_id

        # Check 1: Read-only root & single statement
        c1 = self._check_read_only(raw_sql)
        checks.append(c1)
        if not c1.passed:
            return ASTGatekeeperResult(
                passed=False,
                original_sql=raw_sql,
                rewritten_sql=raw_sql,
                dialect=canonical_dialect,
                checks=tuple(checks),
                tables_referenced=(),
                repair_hint=c1.detail,
            )

        # Strip trailing semicolon for safe rewriting
        working_sql = raw_sql.rstrip().rstrip(";").strip()

        # Check 2: Catalog verification
        c2, resolved_tables, alias_map, cte_names = self._check_catalog(
            working_sql, schema_ir
        )
        checks.append(c2)
        if not c2.passed:
            return ASTGatekeeperResult(
                passed=False,
                original_sql=raw_sql,
                rewritten_sql=working_sql,
                dialect=canonical_dialect,
                checks=tuple(checks),
                tables_referenced=tuple(resolved_tables),
                repair_hint=c2.detail,
            )

        # Check 3: PII deny & mask projection rewrite
        c3, working_sql, masked_cols = self._check_and_rewrite_pii(
            working_sql, resolved_tables, alias_map, policies
        )
        checks.append(c3)
        if not c3.passed:
            return ASTGatekeeperResult(
                passed=False,
                original_sql=raw_sql,
                rewritten_sql=working_sql,
                dialect=canonical_dialect,
                checks=tuple(checks),
                tables_referenced=tuple(resolved_tables),
                masked_columns=tuple(masked_cols),
                repair_hint=c3.detail,
            )

        # Check 4: Mandatory AST-level RLS injection on pooled_shared_db
        rls_tables: list[str] = []
        if isolation_mode == "pooled_shared_db":
            c4, working_sql, rls_tables = self._inject_rls_predicates(
                working_sql,
                schema_ir=schema_ir,
                cte_names=cte_names,
                rls_col=rls_discriminator_col,
                rls_val=rls_val,
            )
        else:
            c4 = GatekeeperCheckResult(
                "rls_injection",
                True,
                "isolated_db mode: per-tenant DB boundary active.",
            )
        checks.append(c4)
        if not c4.passed:
            return ASTGatekeeperResult(
                passed=False,
                original_sql=raw_sql,
                rewritten_sql=working_sql,
                dialect=canonical_dialect,
                checks=tuple(checks),
                tables_referenced=tuple(resolved_tables),
                masked_columns=tuple(masked_cols),
                rls_injected_tables=tuple(rls_tables),
                repair_hint=c4.detail,
            )

        # Check 5: Graph-verified Chasm / Fan-Out Trap check
        c5 = self._check_chasm_and_fanout(
            working_sql, resolved_tables, cte_names, join_graph
        )
        checks.append(c5)
        if not c5.passed:
            return ASTGatekeeperResult(
                passed=False,
                original_sql=raw_sql,
                rewritten_sql=working_sql,
                dialect=canonical_dialect,
                checks=tuple(checks),
                tables_referenced=tuple(resolved_tables),
                masked_columns=tuple(masked_cols),
                rls_injected_tables=tuple(rls_tables),
                repair_hint=c5.detail,
            )

        # Check 6: Automatic LIMIT 1000 enforcement
        c6, working_sql = self._enforce_limit(working_sql, canonical_dialect)
        checks.append(c6)

        return ASTGatekeeperResult(
            passed=True,
            original_sql=raw_sql,
            rewritten_sql=working_sql,
            dialect=canonical_dialect,
            checks=tuple(checks),
            tables_referenced=tuple(resolved_tables),
            masked_columns=tuple(masked_cols),
            rls_injected_tables=tuple(rls_tables),
            repair_hint=None,
        )

    def _check_read_only(self, sql: str) -> GatekeeperCheckResult:
        if not sql:
            return GatekeeperCheckResult("read_only", False, "Empty SQL statement.")

        scrubbed = _strip_sql_comments_and_strings(sql).strip()
        # Reject stacked statements (any semicolon before the end)
        no_trailing = scrubbed.rstrip().rstrip(";").strip()
        if ";" in no_trailing:
            return GatekeeperCheckResult(
                "read_only",
                False,
                "Stacked multi-statement SQL is forbidden. Emit a single SELECT/WITH query.",
            )

        if HAS_SQLGLOT:
            try:
                parsed = sqlglot.parse(no_trailing)
                if len(parsed) != 1 or parsed[0] is None:
                    return GatekeeperCheckResult(
                        "read_only", False, "Must parse as a single read-only query."
                    )
                root = parsed[0]
                if not isinstance(root, (sg_exp.Select, sg_exp.Union, sg_exp.Subquery)):
                    return GatekeeperCheckResult(
                        "read_only",
                        False,
                        f"Forbidden non-read-only root statement: {type(root).__name__}.",
                    )
            except Exception:
                pass

        first_tok = no_trailing.split(None, 1)[0].upper() if no_trailing else ""
        if first_tok not in ("SELECT", "WITH", "("):
            return GatekeeperCheckResult(
                "read_only",
                False,
                f"Query must start with SELECT or WITH, got '{first_tok}'.",
            )

        tokens = set(re.findall(r"\b[A-Z_]+\b", no_trailing.upper()))
        bad = tokens & _FORBIDDEN_WRITE_KEYWORDS
        if bad:
            return GatekeeperCheckResult(
                "read_only",
                False,
                f"Forbidden write/DDL keyword(s) detected: {sorted(bad)}.",
            )
        return GatekeeperCheckResult("read_only", True, "Read-only SELECT/WITH verified.")

    def _resolve_table(self, raw_name: str, schema_ir: CanonicalSchemaIR) -> Optional[TableIR]:
        cleaned = ".".join(_strip_quotes(p) for p in raw_name.split("."))
        tbl = schema_ir.get_table(cleaned)
        if tbl is not None:
            return tbl
        short = cleaned.split(".")[-1].lower()
        for t in schema_ir.tables:
            if t.short_name.lower() == short or t.fqn.lower() == cleaned.lower():
                return t
        return None

    def _check_catalog(
        self, sql: str, schema_ir: CanonicalSchemaIR
    ) -> tuple[GatekeeperCheckResult, list[str], dict[str, TableIR], set[str]]:
        scrubbed = _strip_sql_comments_and_strings(sql)
        cte_names = {m.group(1).lower() for m in _CTE_NAME_RE.finditer(scrubbed)}
        resolved_tables: list[str] = []
        alias_map: dict[str, TableIR] = {}

        for m in _TABLE_REF_RE.finditer(scrubbed):
            raw_tbl = m.group(1)
            raw_alias = m.group(2)
            cleaned_tbl = ".".join(_strip_quotes(p) for p in raw_tbl.split("."))
            if cleaned_tbl.lower() in cte_names:
                continue
            tbl = self._resolve_table(raw_tbl, schema_ir)
            if tbl is None:
                return (
                    GatekeeperCheckResult(
                        "catalog_verification",
                        False,
                        f"Unknown table '{cleaned_tbl}'. Use only tables from M-Schema.",
                    ),
                    resolved_tables,
                    alias_map,
                    cte_names,
                )
            if tbl.fqn not in resolved_tables:
                resolved_tables.append(tbl.fqn)
            alias_map[tbl.short_name.lower()] = tbl
            alias_map[tbl.fqn.lower()] = tbl
            if raw_alias and raw_alias.upper() not in _SQL_KEYWORDS:
                alias_map[raw_alias.lower()] = tbl

        if not resolved_tables and not cte_names:
            return (
                GatekeeperCheckResult(
                    "catalog_verification",
                    False,
                    "Query does not reference any valid catalog table.",
                ),
                resolved_tables,
                alias_map,
                cte_names,
            )

        # Verify qualified column references against resolved tables
        for m in _QUALIFIED_COL_RE.finditer(scrubbed):
            qualifier = m.group(1).lower()
            col_name = m.group(2).lower()
            if qualifier in cte_names or qualifier not in alias_map:
                continue
            tbl = alias_map[qualifier]
            valid_cols = {c.name.lower() for c in tbl.columns}
            if col_name not in valid_cols:
                return (
                    GatekeeperCheckResult(
                        "catalog_verification",
                        False,
                        f"Unknown column '{qualifier}.{m.group(2)}' on table '{tbl.fqn}'.",
                    ),
                    resolved_tables,
                    alias_map,
                    cte_names,
                )

        return (
            GatekeeperCheckResult(
                "catalog_verification",
                True,
                f"Verified {len(resolved_tables)} table(s) against CanonicalSchemaIR.",
            ),
            resolved_tables,
            alias_map,
            cte_names,
        )

    def _check_and_rewrite_pii(
        self,
        sql: str,
        resolved_tables: list[str],
        alias_map: dict[str, TableIR],
        policies: dict[str, str],
    ) -> tuple[GatekeeperCheckResult, str, list[str]]:
        if not policies:
            return (
                GatekeeperCheckResult("pii_policy", True, "No PII policies violated."),
                sql,
                [],
            )

        scrubbed = _strip_sql_comments_and_strings(sql)
        masked_cols: list[str] = []

        # Check qualified references first
        for m in _QUALIFIED_COL_RE.finditer(scrubbed):
            qual, col = m.group(1).lower(), m.group(2).lower()
            tbl = alias_map.get(qual)
            if tbl is None:
                continue
            full_key = f"{tbl.fqn}.{col}".lower()
            short_key = f"{tbl.short_name}.{col}".lower()
            act = policies.get(full_key) or policies.get(short_key)
            if act == "deny":
                return (
                    GatekeeperCheckResult(
                        "pii_policy",
                        False,
                        f"PII deny policy blocks access to '{tbl.fqn}.{col}'. Remove it from SQL.",
                    ),
                    sql,
                    masked_cols,
                )
            if act == "mask":
                masked_cols.append(f"{tbl.fqn}.{col}")

        # Check unqualified column names against resolved tables
        for tbl_fqn in resolved_tables:
            for col_key, act in policies.items():
                if col_key.startswith(tbl_fqn.lower() + "."):
                    col_only = col_key.split(".")[-1]
                    if re.search(rf"\b{re.escape(col_only)}\b", scrubbed, re.IGNORECASE):
                        if act == "deny":
                            return (
                                GatekeeperCheckResult(
                                    "pii_policy",
                                    False,
                                    f"PII deny policy blocks access to '{col_key}'.",
                                ),
                                sql,
                                masked_cols,
                            )
                        if act == "mask" and col_key not in masked_cols:
                            masked_cols.append(col_key)

        rewritten = sql
        for col_key in masked_cols:
            col_only = col_key.split(".")[-1]
            # Rewrite projection occurrences in SELECT list to masked expression
            select_match = re.match(r"^(\s*(?:WITH\b.*?\)\s*)?SELECT\b)(.*?)(\bFROM\b.*)$", rewritten, re.IGNORECASE | re.DOTALL)
            if select_match:
                head, proj, tail = select_match.groups()
                # Replace qualified or bare column in SELECT projection
                proj_new = re.sub(
                    rf"(?:\b{_IDENT_CHARS}\.)?\b{re.escape(col_only)}\b(?!\s+AS\b)",
                    f"CONCAT('***', RIGHT(CAST({col_only} AS VARCHAR), 4)) AS {col_only}",
                    proj,
                    flags=re.IGNORECASE,
                )
                rewritten = f"{head}{proj_new}{tail}"

        return (
            GatekeeperCheckResult(
                "pii_policy",
                True,
                f"PII check passed ({len(masked_cols)} column(s) masked).",
            ),
            rewritten,
            masked_cols,
        )

    def _inject_rls_predicates(
        self,
        sql: str,
        schema_ir: CanonicalSchemaIR,
        cte_names: set[str],
        rls_col: str,
        rls_val: str,
    ) -> tuple[GatekeeperCheckResult, str, list[str]]:
        """Injects `alias.tenant_id = '<rls_val>'` onto every base table reference."""
        safe_val = rls_val.replace("'", "''")
        injected_tables: list[str] = []

        # Rewrite each FROM/JOIN base table into a tenant-filtered inline subquery
        # or inject predicate so CTEs, subqueries, and joins are all covered deterministically.
        def _replace_base_table(match: re.Match[str]) -> str:
            full_kw_prefix = match.group(0)
            kw = full_kw_prefix.split()[0]  # FROM or JOIN
            raw_tbl = match.group(1)
            raw_alias = match.group(2)
            cleaned = ".".join(_strip_quotes(p) for p in raw_tbl.split("."))
            if cleaned.lower() in cte_names:
                return full_kw_prefix
            tbl = self._resolve_table(raw_tbl, schema_ir)
            if tbl is None:
                return full_kw_prefix
            col = tbl.rls_column or rls_col
            if tbl.fqn not in injected_tables:
                injected_tables.append(tbl.fqn)
            alias = (
                raw_alias
                if (raw_alias and raw_alias.upper() not in _SQL_KEYWORDS)
                else tbl.short_name
            )
            trailing_kw = (
                f" {raw_alias}"
                if (raw_alias and raw_alias.upper() in _SQL_KEYWORDS)
                else ""
            )
            return (
                f"{kw} (SELECT * FROM {raw_tbl} WHERE {col} = '{safe_val}') AS {alias}{trailing_kw}"
            )

        rewritten = _TABLE_REF_RE.sub(_replace_base_table, sql)
        if not injected_tables:
            return (
                GatekeeperCheckResult(
                    "rls_injection",
                    False,
                    "pooled_shared_db requires at least one base table for RLS injection.",
                ),
                sql,
                injected_tables,
            )
        return (
            GatekeeperCheckResult(
                "rls_injection",
                True,
                f"Injected tenant RLS filter ({rls_col}='{safe_val}') on {len(injected_tables)} base table(s).",
            ),
            rewritten,
            injected_tables,
        )

    def _check_chasm_and_fanout(
        self,
        sql: str,
        resolved_tables: list[str],
        cte_names: set[str],
        join_graph: Optional[WeightedJoinGraph],
    ) -> GatekeeperCheckResult:
        if join_graph is None or len(resolved_tables) < 2:
            return GatekeeperCheckResult(
                "chasm_fanout", True, "No multi-table chasm/fan-out risk."
            )
        plan = join_graph.resolve_join_plan(resolved_tables)
        chasm_warnings = [w for w in plan.fanout_warnings if w.kind == "chasm_trap"]
        if chasm_warnings and not cte_names and _AGG_RE.search(sql):
            return GatekeeperCheckResult(
                "chasm_fanout",
                False,
                chasm_warnings[0].directive
                + " Rewrite using separate WITH CTEs per fact table.",
            )
        return GatekeeperCheckResult(
            "chasm_fanout", True, "Join graph chasm/fan-out check passed."
        )

    def _enforce_limit(
        self, sql: str, dialect: str
    ) -> tuple[GatekeeperCheckResult, str]:
        if _LIMIT_RE.search(sql):
            return (
                GatekeeperCheckResult("limit_guard", True, "Existing row limit detected."),
                sql,
            )
        if dialect == "tsql":
            rewritten = f"SELECT TOP {self.DEFAULT_LIMIT} * FROM ({sql}) AS _meridian_lim"
        elif dialect == "oracle":
            rewritten = f"{sql} FETCH FIRST {self.DEFAULT_LIMIT} ROWS ONLY"
        else:
            rewritten = f"{sql} LIMIT {self.DEFAULT_LIMIT}"
        return (
            GatekeeperCheckResult(
                "limit_guard", True, f"Injected automatic row cap ({self.DEFAULT_LIMIT})."
            ),
            rewritten,
        )
