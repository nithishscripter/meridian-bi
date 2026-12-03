"""Hardened 6-Check SQL AST Gatekeeper (Zero Regex Security Bypasses).

Closes every security and correctness bypass identified in the Meridian BI audit:
  1. Read-Only Guard: Single SELECT/WITH statement only; blocks multi-statement `;`
     injection and all DML/DDL keywords outside string literals.
  2. Full Catalog Verification: Verifies every table AND every column (including
     unqualified columns like ``SELECT fake_col FROM orders``) across outer queries,
     CTEs, subqueries, comma-joins, and UNION branches.
  3. PII ``deny`` & ``mask`` Enforcement + ``SELECT *`` Expansion:
     - ``SELECT *`` / ``SELECT alias.*`` NEVER bypasses PII; expands into explicit
       non-denied columns with dialect-valid masking on ``mask`` columns.
     - Explicit references to ``deny`` columns anywhere in the SQL are blocked.
     - Uses dialect-valid masking (``'***' || SUBSTR(CAST(col AS TEXT), -4)`` on
       SQLite/Oracle; ``CONCAT('***', RIGHT(CAST(col AS VARCHAR), 4))`` elsewhere).
  4. Parameterized AST RLS Injection:
     - Walks EVERY base table across outer queries, CTEs, subqueries, UNIONs, and
       comma-joins (``FROM orders, customers``).
     - Injects parameterized ``<ref>.<rls_col> = :bound_tenant_id`` into every scope's
       WHERE clause (never corrupting string literals, never breaking ``schema.table.col``,
       and never interpolating raw tenant IDs into SQL strings).
  5. Real Multi-Fact Chasm & 1:N Fan-Out Guard (No Dummy-CTE Bypass):
     - Evaluates each query scope independently: a dummy CTE (``WITH x AS (SELECT 1)``)
       cannot bypass chasm detection when two facts are still joined & aggregated in the
       same scope. Pre-aggregating each fact in its own CTE passes cleanly.
  6. Outer Dialect-Aware Row Limit:
     - Subquery/CTE ``LIMIT`` never suppresses outer limit enforcement.
     - Normalizes dialect via ``DialectRegistry`` (so both ``mssql`` and ``tsql`` emit
       ``SELECT TOP N``; ``oracle`` emits ``FETCH FIRST N ROWS ONLY``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.engine.dialects import DialectRegistry
from meridian_bi.feedback_engine.chat_extractor import SQLToken, tokenize_sql
from meridian_bi.join_graph.chasm_detector import ChasmAndFanOutDetector
from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph
from meridian_bi.relation_engine.discovery import ensure_canonical_ir
from meridian_bi.schema_ir.models import CanonicalSchemaIR, TableIR
from meridian_bi.semantic_layer.models import PIIPolicyModel

try:  # Optional real sqlglot validation
    import sqlglot as _sqlglot  # type: ignore[import-not-found]
    from sqlglot import exp as _sg_exp  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - stdlib tokenizer/AST engine
    _sqlglot = None
    _sg_exp = None


_FORBIDDEN_DML_DDL = frozenset(
    {
        "insert", "update", "delete", "drop", "alter", "truncate", "create", "grant",
        "revoke", "merge", "replace", "exec", "execute", "call", "copy", "attach",
        "detach", "pragma", "vacuum", "reindex", "load", "unload", "set",
    }
)
_AGG_FUNCS = frozenset({"sum", "count", "avg", "min", "max"})
_SQL_KEYWORDS = frozenset(
    {
        "select", "distinct", "all", "from", "where", "join", "inner", "left", "right",
        "full", "outer", "cross", "natural", "on", "using", "group", "by", "having",
        "order", "asc", "desc", "nulls", "first", "last", "limit", "offset", "fetch",
        "next", "row", "rows", "only", "top", "percent", "as", "and", "or", "not", "in",
        "is", "null", "true", "false", "between", "like", "ilike", "similar", "to",
        "escape", "case", "when", "then", "else", "end", "with", "recursive",
        "materialized", "union", "intersect", "except", "exists", "any", "some",
        "cast", "coalesce", "nullif", "filter", "over", "partition", "range",
        "unbounded", "preceding", "following", "current", "interval", "day", "days",
        "week", "month", "quarter", "year", "hour", "minute", "second", "date", "time",
        "timestamp", "timestamptz", "int", "integer", "bigint", "smallint", "numeric",
        "decimal", "float", "double", "real", "varchar", "char", "text", "boolean",
        "bool", "uuid", "json", "jsonb", "sum", "count", "avg", "min", "max",
    }
)
_CLAUSE_STOP = frozenset(
    {"where", "group", "having", "order", "limit", "offset", "fetch", "union", "intersect", "except"}
)
_JOIN_START = frozenset({"inner", "left", "right", "full", "outer", "cross", "natural", "join"})


class GatekeeperViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_name: str
    code: str
    message: str
    identifier: str = ""


class GatekeeperResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowed: bool
    rewritten_sql: str
    bound_params: dict[str, Any] = Field(default_factory=dict)
    violations: list[GatekeeperViolation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rls_tables_enforced: list[str] = Field(default_factory=list)
    pii_columns_masked: list[str] = Field(default_factory=list)
    limit_applied: bool = False


@dataclass
class _TableRef:
    raw_name: str
    fq_name: str | None  # Resolved Layer 1 FQN, or None if CTE/subquery
    alias: str  # Qualifier used in SQL (either explicit alias or raw table name)
    is_cte_or_subquery: bool
    table_ir: TableIR | None


@dataclass
class _QueryScope:
    start_tok: int
    end_tok: int
    select_kw_idx: int
    select_list_start: int
    select_list_end: int  # index of FROM (or end_tok)
    from_kw_idx: int | None
    where_kw_idx: int | None
    where_end_idx: int  # where WHERE ends (start of GROUP/HAVING/ORDER/LIMIT/end_tok)
    tables: list[_TableRef] = field(default_factory=list)
    alias_map: dict[str, _TableRef] = field(default_factory=dict)
    select_aliases: set[str] = field(default_factory=set)
    aggregated_tables: set[str] = field(default_factory=set)
    has_cross_join: bool = False
    is_cte: bool = False
    cte_name: str | None = None
    cte_output_cols: set[str] = field(default_factory=set)
    child_scopes: list["_QueryScope"] = field(default_factory=list)


def _find_matching_paren(tokens: Sequence[SQLToken], open_idx: int, limit_end: int) -> int:
    depth = 0
    for idx in range(open_idx, limit_end):
        if tokens[idx].value == "(":
            depth += 1
        elif tokens[idx].value == ")":
            depth -= 1
            if depth == 0:
                return idx
    return limit_end - 1


def _read_dotted(tokens: Sequence[SQLToken], start: int, end: int) -> tuple[str, int]:
    parts = [tokens[start].value]
    idx = start + 1
    while idx + 1 < end and tokens[idx].value == "." and tokens[idx + 1].kind == "WORD":
        parts.append(tokens[idx + 1].value)
        idx += 2
    return ".".join(parts), idx


def _mask_expr(col_sql: str, canonical_dialect: str) -> str:
    if canonical_dialect in ("sqlite", "oracle"):
        cast_type = "VARCHAR2(255)" if canonical_dialect == "oracle" else "TEXT"
        return f"('***' || SUBSTR(CAST({col_sql} AS {cast_type}), -4))"
    if canonical_dialect == "bigquery":
        return f"CONCAT('***', RIGHT(CAST({col_sql} AS STRING), 4))"
    if canonical_dialect == "clickhouse":
        return f"concat('***', right(toString({col_sql}), 4))"
    if canonical_dialect == "mssql":
        return f"CONCAT('***', RIGHT(CAST({col_sql} AS NVARCHAR(255)), 4))"
    return f"CONCAT('***', RIGHT(CAST({col_sql} AS VARCHAR), 4))"


class HardenedSQLASTGatekeeper:
    """Deterministic 6-check AST gatekeeper enforcing read-only, catalog, PII, RLS, chasm, and LIMIT."""

    def __init__(
        self,
        *,
        default_limit: int = 1000,
        rls_param_name: str = "bound_tenant_id",
        pooled_rls_columns: Sequence[str] = ("tenant_id",),
    ) -> None:
        self.default_limit = default_limit
        self.rls_param_name = rls_param_name
        self.pooled_rls_columns = tuple(c.lower() for c in pooled_rls_columns)

    def validate_and_rewrite(
        self,
        sql: str,
        *,
        dialect: str,
        schema_ir: CanonicalSchemaIR | Any,
        graph: SteinerJoinGraph | Any | None = None,
        pii_policies: Sequence[PIIPolicyModel] = (),
        tenant_id: str | None = None,
        enforce_rls: bool = False,
        max_rows: int | None = None,
    ) -> GatekeeperResult:
        ir = ensure_canonical_ir(schema_ir)
        canonical_dialect = DialectRegistry.get(dialect).canonical_name
        row_cap = max_rows or self.default_limit

        raw_sql = (sql or "").strip()
        if raw_sql.endswith(";"):
            raw_sql = raw_sql[:-1].strip()

        tokens = tokenize_sql(raw_sql)
        violations: list[GatekeeperViolation] = []
        warnings: list[str] = []

        # ------------------------------------------------------------------
        # CHECK 1: Read-Only & Single-Statement Guard
        # ------------------------------------------------------------------
        if not tokens:
            return GatekeeperResult(
                allowed=False,
                rewritten_sql=raw_sql,
                violations=[
                    GatekeeperViolation(
                        check_name="read_only",
                        code="EMPTY_SQL",
                        message="Empty SQL query is not allowed.",
                    )
                ],
            )

        if any(t.value == ";" for t in tokens):
            violations.append(
                GatekeeperViolation(
                    check_name="read_only",
                    code="MULTI_STATEMENT",
                    message="Multiple SQL statements separated by ';' are forbidden.",
                )
            )

        if tokens[0].lower not in ("select", "with"):
            violations.append(
                GatekeeperViolation(
                    check_name="read_only",
                    code="NON_SELECT_STATEMENT",
                    message=f"Only SELECT / WITH queries are allowed; found '{tokens[0].value}'.",
                    identifier=tokens[0].value,
                )
            )

        for tok in tokens:
            if tok.kind == "WORD" and tok.lower in _FORBIDDEN_DML_DDL:
                violations.append(
                    GatekeeperViolation(
                        check_name="read_only",
                        code="FORBIDDEN_KEYWORD",
                        message=f"Forbidden write/DDL keyword '{tok.value}' detected.",
                        identifier=tok.value,
                    )
                )

        # Optional real sqlglot syntax & read-only double-check when available
        if _sqlglot is not None and _sg_exp is not None and not violations:
            try:
                stmts = _sqlglot.parse(raw_sql, read=canonical_dialect if canonical_dialect != "mssql" else "tsql")
                if len(stmts) != 1 or not isinstance(stmts[0], (_sg_exp.Select, _sg_exp.Union)):
                    violations.append(
                        GatekeeperViolation(
                            check_name="read_only",
                            code="NON_SELECT_AST",
                            message="sqlglot AST verified query is not a single SELECT/UNION.",
                        )
                    )
            except Exception as exc:
                violations.append(
                    GatekeeperViolation(
                        check_name="read_only",
                        code="SYNTAX_ERROR",
                        message=f"SQL syntax error: {exc}",
                    )
                )

        if violations:
            return GatekeeperResult(allowed=False, rewritten_sql=raw_sql, violations=violations)

        # Build Layer 1 schema lookup maps
        by_fq: dict[str, TableIR] = {fq.lower(): t for fq, t in ir.tables.items()}
        by_short: dict[str, TableIR] = {t.table_name.lower(): t for t in ir.tables.values()}

        def resolve_table(raw_name: str) -> TableIR | None:
            low = raw_name.strip().lower()
            return by_fq.get(low) or by_short.get(low.split(".")[-1])

        # Build PII policy lookup: (fq_lower, col_lower) -> "deny" | "mask"
        pii_map: dict[tuple[str, str], str] = {}
        for pol in pii_policies:
            parts = pol.column_ref.split(".")
            if len(parts) >= 2:
                t_obj = resolve_table(".".join(parts[:-1]))
                if t_obj is not None:
                    pii_map[(t_obj.fq_name.lower(), parts[-1].lower())] = pol.action
                pii_map[(".".join(parts[:-1]).lower(), parts[-1].lower())] = pol.action

        # Parse all scopes (CTEs, outer query, UNION branches, subqueries)
        all_scopes, cte_outputs = self._parse_all_scopes(tokens, 0, len(tokens), resolve_table)

        # ------------------------------------------------------------------
        # CHECK 2: Full Catalog Verification (Tables + Qualified & Unqualified Columns)
        # ------------------------------------------------------------------
        for sc in all_scopes:
            for tref in sc.tables:
                if not tref.is_cte_or_subquery and tref.table_ir is None:
                    violations.append(
                        GatekeeperViolation(
                            check_name="catalog",
                            code="UNKNOWN_TABLE",
                            message=f"Unknown table '{tref.raw_name}' not found in tenant schema.",
                            identifier=tref.raw_name,
                        )
                    )

            self._verify_scope_columns(
                tokens, sc, cte_outputs, pii_map, violations
            )

        # ------------------------------------------------------------------
        # CHECK 5: Multi-Fact Chasm Trap & 1:N Fan-Out Guard (Per-Scope; No Dummy-CTE Bypass)
        # ------------------------------------------------------------------
        steiner: SteinerJoinGraph | None = None
        if graph is not None:
            steiner = graph.to_steiner_graph() if hasattr(graph, "to_steiner_graph") else graph

        if steiner is not None:
            detector = ChasmAndFanOutDetector()
            table_roles = {fq: t.table_role for fq, t in ir.tables.items()}
            for sc in all_scopes:
                real_tables = [t.fq_name for t in sc.tables if t.fq_name is not None]
                if len(set(real_tables)) < 2:
                    continue
                if not sc.aggregated_tables:
                    continue
                # Find edges connecting tables in THIS scope
                real_set = set(real_tables)
                scope_edges = [
                    e
                    for e in steiner.edges
                    if e.source_table in real_set and e.target_table in real_set
                ]
                chasm_warnings = detector.analyze(
                    scope_edges,
                    table_roles=table_roles,
                    aggregated_tables=sc.aggregated_tables,
                )
                for cw in chasm_warnings:
                    if cw.severity == "high" or cw.kind in ("chasm_trap", "one_to_many_fanout"):
                        violations.append(
                            GatekeeperViolation(
                                check_name="chasm_fanout",
                                code=cw.kind.upper(),
                                message=cw.directive,
                                identifier=",".join(sorted(cw.tables_involved)),
                            )
                        )
                    else:
                        warnings.append(cw.directive)

        if violations:
            return GatekeeperResult(
                allowed=False,
                rewritten_sql=raw_sql,
                violations=violations,
                warnings=warnings,
            )

        # ------------------------------------------------------------------
        # CHECK 3 & 4: Deterministic AST Span Edits for:
        #   - SELECT * / alias.* PII expansion (omit deny, mask mask-cols)
        #   - Explicit PII mask column wrapping in SELECT list
        #   - Parameterized RLS injection into EVERY scope with pooled base tables
        # ------------------------------------------------------------------
        # Collect span replacements as (start_char, end_char, replacement_text)
        edits: list[tuple[int, int, str]] = []
        pii_masked: list[str] = []
        rls_enforced: list[str] = []
        bound_params: dict[str, Any] = {}

        for sc in all_scopes:
            # 3A: SELECT * expansion & explicit PII mask wrapping
            self._plan_pii_edits(
                raw_sql,
                tokens,
                sc,
                pii_map,
                canonical_dialect,
                edits,
                pii_masked,
            )

            # 4: Parameterized RLS predicates for EVERY base table in this scope
            if enforce_rls and tenant_id is not None:
                rls_preds: list[str] = []
                for tref in sc.tables:
                    if tref.is_cte_or_subquery or tref.table_ir is None:
                        continue
                    rls_col = self._find_rls_column(tref.table_ir)
                    if rls_col is None:
                        continue
                    qualifier = tref.alias
                    pred = f"{qualifier}.{rls_col} = :{self.rls_param_name}"
                    if pred not in rls_preds:
                        rls_preds.append(pred)
                    if tref.fq_name and tref.fq_name not in rls_enforced:
                        rls_enforced.append(tref.fq_name)

                if rls_preds:
                    bound_params[self.rls_param_name] = tenant_id
                    joined_rls = " AND ".join(rls_preds)
                    if sc.where_kw_idx is not None:
                        # Wrap existing WHERE expression in parentheses and AND with RLS
                        w_start_char = tokens[sc.where_kw_idx + 1].start
                        w_end_char = tokens[sc.where_end_idx - 1].end
                        existing_where = raw_sql[w_start_char:w_end_char]
                        edits.append(
                            (w_start_char, w_end_char, f"({existing_where}) AND {joined_rls}")
                        )
                    else:
                        # Insert WHERE <rls> right before GROUP/HAVING/ORDER/LIMIT/scope_end
                        insert_pos = (
                            tokens[sc.where_end_idx].start
                            if sc.where_end_idx < len(tokens)
                            else len(raw_sql)
                        )
                        # If inserting right before closing ')' of CTE/subquery, keep tidy spacing
                        edits.append((insert_pos, insert_pos, f" WHERE {joined_rls} "))

        rewritten = self._apply_edits(raw_sql, edits)

        # ------------------------------------------------------------------
        # CHECK 6: Outermost Dialect-Aware Row Limit Enforcement
        # ------------------------------------------------------------------
        rewritten, limit_applied = self._enforce_outer_limit(
            rewritten, canonical_dialect, row_cap
        )

        return GatekeeperResult(
            allowed=True,
            rewritten_sql=rewritten.strip(),
            bound_params=bound_params,
            violations=[],
            warnings=warnings,
            rls_tables_enforced=rls_enforced,
            pii_columns_masked=list(dict.fromkeys(pii_masked)),
            limit_applied=limit_applied,
        )

    def _find_rls_column(self, table_ir: TableIR) -> str | None:
        rls_attr = getattr(table_ir, "rls_column", None)
        if rls_attr and rls_attr in table_ir.columns:
            return rls_attr
        for cname in table_ir.columns:
            if cname.lower() in self.pooled_rls_columns:
                return cname
        return None

    def _parse_all_scopes(
        self,
        tokens: Sequence[SQLToken],
        start: int,
        end: int,
        resolve_table: Any,
        known_ctes: dict[str, set[str]] | None = None,
    ) -> tuple[list[_QueryScope], dict[str, set[str]]]:
        """Recursively parse CTEs, UNION branches, subqueries, and outer SELECT scopes."""
        scopes: list[_QueryScope] = []
        cte_outputs: dict[str, set[str]] = dict(known_ctes or {})
        i = start

        # Strip wrapping parens
        while end - start >= 2 and tokens[start].value == "(" and _find_matching_paren(tokens, start, end) == end - 1:
            start += 1
            end -= 1
            i = start

        # Parse WITH CTE definitions
        if i < end and tokens[i].lower == "with":
            i += 1
            if i < end and tokens[i].lower == "recursive":
                i += 1
            while i < end:
                if tokens[i].kind != "WORD":
                    break
                cte_name = tokens[i].value
                i += 1
                explicit_cols: set[str] = set()
                if i < end and tokens[i].value == "(":
                    close = _find_matching_paren(tokens, i, end)
                    for t in tokens[i + 1 : close]:
                        if t.kind == "WORD":
                            explicit_cols.add(t.lower)
                    i = close + 1
                if i < end and tokens[i].lower == "as":
                    i += 1
                if i < end and tokens[i].lower in ("materialized", "not"):
                    i += 1
                    if i < end and tokens[i].lower == "materialized":
                        i += 1
                if i < end and tokens[i].value == "(":
                    close = _find_matching_paren(tokens, i, end)
                    sub_scopes, sub_ctes = self._parse_all_scopes(
                        tokens, i + 1, close, resolve_table, cte_outputs
                    )
                    cte_outputs.update(sub_ctes)
                    out_cols = set(explicit_cols)
                    for ss in sub_scopes:
                        ss.is_cte = True
                        ss.cte_name = cte_name.lower()
                        out_cols.update(ss.select_aliases)
                        for tref in ss.tables:
                            if tref.table_ir is not None:
                                # Keep explicit projections prioritized
                                pass
                    cte_outputs[cte_name.lower()] = out_cols
                    scopes.extend(sub_scopes)
                    i = close + 1
                if i < end and tokens[i].value == ",":
                    i += 1
                    continue
                break

        # Split remaining range by top-level UNION / INTERSECT / EXCEPT
        branches: list[tuple[int, int]] = []
        b_start = i
        depth = 0
        j = i
        while j < end:
            if tokens[j].value == "(":
                depth += 1
            elif tokens[j].value == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and tokens[j].lower in ("union", "intersect", "except"):
                branches.append((b_start, j))
                j += 1
                if j < end and tokens[j].lower in ("all", "distinct"):
                    j += 1
                b_start = j
                continue
            j += 1
        if b_start < end:
            branches.append((b_start, end))

        for bs, be in branches:
            sc, sub_scopes = self._parse_single_select(
                tokens, bs, be, resolve_table, cte_outputs
            )
            if sc is not None:
                scopes.append(sc)
                scopes.extend(sub_scopes)

        return scopes, cte_outputs

    def _parse_single_select(
        self,
        tokens: Sequence[SQLToken],
        start: int,
        end: int,
        resolve_table: Any,
        cte_outputs: dict[str, set[str]],
    ) -> tuple[_QueryScope | None, list[_QueryScope]]:
        i = start
        while i < end and tokens[i].lower != "select":
            i += 1
        if i >= end:
            return None, []
        select_kw_idx = i
        i += 1
        if i < end and tokens[i].lower in ("distinct", "all"):
            i += 1
        if i < end and tokens[i].lower == "top" and i + 1 < end and tokens[i + 1].kind == "NUMBER":
            i += 2

        sel_list_start = i
        depth = 0
        from_kw_idx: int | None = None
        while i < end:
            if tokens[i].value == "(":
                depth += 1
            elif tokens[i].value == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and tokens[i].lower == "from":
                from_kw_idx = i
                break
            elif depth == 0 and tokens[i].lower in _CLAUSE_STOP:
                break
            i += 1
        sel_list_end = i

        nested_scopes: list[_QueryScope] = []
        tables: list[_TableRef] = []
        alias_map: dict[str, _TableRef] = {}
        has_cross_join = False
        where_kw_idx: int | None = None
        where_end_idx = end

        def _register_tref(tref: _TableRef) -> None:
            tables.append(tref)
            alias_map[tref.alias.lower()] = tref
            alias_map[tref.raw_name.lower()] = tref
            alias_map[tref.raw_name.split(".")[-1].lower()] = tref

        def _consume_from_item(pos: int) -> int:
            if pos >= end:
                return pos
            if tokens[pos].value == "(":
                close = _find_matching_paren(tokens, pos, end)
                sub_s, sub_c = self._parse_all_scopes(
                    tokens, pos + 1, close, resolve_table, cte_outputs
                )
                nested_scopes.extend(sub_s)
                pos = close + 1
                alias = f"__subq_{pos}"
                if pos < end and tokens[pos].lower == "as":
                    pos += 1
                if pos < end and tokens[pos].kind == "WORD" and tokens[pos].lower not in (_CLAUSE_STOP | _JOIN_START | {"on", "using"}):
                    alias = tokens[pos].value
                    pos += 1
                out_cols: set[str] = set()
                for ss in sub_s:
                    out_cols.update(ss.select_aliases)
                cte_outputs[alias.lower()] = out_cols
                _register_tref(
                    _TableRef(
                        raw_name=alias,
                        fq_name=None,
                        alias=alias,
                        is_cte_or_subquery=True,
                        table_ir=None,
                    )
                )
                return pos
            if tokens[pos].kind == "WORD":
                raw_tbl, pos = _read_dotted(tokens, pos, end)
                # Default qualifier is raw_tbl if unaliased (preserves public.orders.col!)
                alias = raw_tbl
                if pos < end and tokens[pos].lower == "as":
                    pos += 1
                    if pos < end and tokens[pos].kind == "WORD":
                        alias = tokens[pos].value
                        pos += 1
                elif (
                    pos < end
                    and tokens[pos].kind == "WORD"
                    and tokens[pos].lower not in (_CLAUSE_STOP | _JOIN_START | {"on", "using"})
                ):
                    alias = tokens[pos].value
                    pos += 1
                is_cte = raw_tbl.lower() in cte_outputs
                t_ir = None if is_cte else resolve_table(raw_tbl)
                _register_tref(
                    _TableRef(
                        raw_name=raw_tbl,
                        fq_name=t_ir.fq_name if t_ir is not None else None,
                        alias=alias,
                        is_cte_or_subquery=is_cte,
                        table_ir=t_ir,
                    )
                )
                return pos
            return pos + 1

        if from_kw_idx is not None:
            i = from_kw_idx + 1
            i = _consume_from_item(i)
            while i < end:
                tlow = tokens[i].lower
                if tlow in _CLAUSE_STOP:
                    break
                if tokens[i].value == ",":
                    has_cross_join = True
                    i += 1
                    i = _consume_from_item(i)
                    continue
                if tlow in _JOIN_START:
                    if tlow == "cross":
                        has_cross_join = True
                    while i < end and tokens[i].lower in (_JOIN_START - {"join"}):
                        if tokens[i].lower == "cross":
                            has_cross_join = True
                        i += 1
                    if i < end and tokens[i].lower == "join":
                        i += 1
                    i = _consume_from_item(i)
                    # Skip ON (...) or USING (...) while recursing into any subqueries
                    if i < end and tokens[i].lower in ("on", "using"):
                        i += 1
                        depth = 0
                        while i < end:
                            if tokens[i].value == "(":
                                depth += 1
                            elif tokens[i].value == ")":
                                depth = max(0, depth - 1)
                            elif depth == 0 and tokens[i].lower in (_CLAUSE_STOP | _JOIN_START):
                                break
                            elif depth == 0 and tokens[i].value == ",":
                                break
                            i += 1
                    continue
                i += 1

        # Scan WHERE clause (and detect subqueries inside WHERE)
        if i < end and tokens[i].lower == "where":
            where_kw_idx = i
            i += 1
            depth = 0
            while i < end:
                if tokens[i].value == "(":
                    close = _find_matching_paren(tokens, i, end)
                    if i + 1 < close and tokens[i + 1].lower in ("select", "with"):
                        sub_s, _ = self._parse_all_scopes(
                            tokens, i + 1, close, resolve_table, cte_outputs
                        )
                        nested_scopes.extend(sub_s)
                    i = close + 1
                    continue
                if depth == 0 and tokens[i].lower in (_CLAUSE_STOP - {"where"}):
                    break
                i += 1
            where_end_idx = i
        else:
            where_end_idx = i

        # Collect SELECT aliases and aggregated tables in this scope
        select_aliases: set[str] = set()
        aggregated_tables: set[str] = set()
        self._collect_select_metadata(
            tokens, sel_list_start, sel_list_end, tables, alias_map, select_aliases, aggregated_tables
        )

        sc = _QueryScope(
            start_tok=start,
            end_tok=end,
            select_kw_idx=select_kw_idx,
            select_list_start=sel_list_start,
            select_list_end=sel_list_end,
            from_kw_idx=from_kw_idx,
            where_kw_idx=where_kw_idx,
            where_end_idx=where_end_idx,
            tables=tables,
            alias_map=alias_map,
            select_aliases=select_aliases,
            aggregated_tables=aggregated_tables,
            has_cross_join=has_cross_join,
            child_scopes=nested_scopes,
        )
        return sc, nested_scopes

    def _collect_select_metadata(
        self,
        tokens: Sequence[SQLToken],
        sel_start: int,
        sel_end: int,
        tables: Sequence[_TableRef],
        alias_map: dict[str, _TableRef],
        select_aliases: set[str],
        aggregated_tables: set[str],
    ) -> None:
        # Split top-level SELECT items
        items: list[tuple[int, int]] = []
        curr = sel_start
        depth = 0
        for idx in range(sel_start, sel_end):
            if tokens[idx].value == "(":
                depth += 1
            elif tokens[idx].value == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and tokens[idx].value == ",":
                items.append((curr, idx))
                curr = idx + 1
        if curr < sel_end:
            items.append((curr, sel_end))

        for s_i, e_i in items:
            if s_i >= e_i:
                continue
            # Track output alias / column name
            if e_i - s_i >= 2 and tokens[e_i - 2].lower == "as" and tokens[e_i - 1].kind == "WORD":
                select_aliases.add(tokens[e_i - 1].lower)
            elif tokens[e_i - 1].kind == "WORD" and tokens[e_i - 1].lower not in _SQL_KEYWORDS:
                select_aliases.add(tokens[e_i - 1].lower)
            elif tokens[s_i].value == "*":
                for tref in tables:
                    if tref.table_ir is not None:
                        select_aliases.update(c.lower() for c in tref.table_ir.columns)

            # Check for aggregate functions and attribute them to tables
            j = s_i
            while j < e_i:
                if (
                    tokens[j].kind == "WORD"
                    and tokens[j].lower in _AGG_FUNCS
                    and j + 1 < e_i
                    and tokens[j + 1].value == "("
                ):
                    close = _find_matching_paren(tokens, j + 1, e_i)
                    k = j + 2
                    found_table = False
                    while k < close:
                        if tokens[k].kind == "WORD" and k + 2 < close and tokens[k + 1].value == ".":
                            dotted, next_k = _read_dotted(tokens, k, close)
                            t_key = ".".join(dotted.split(".")[:-1]).lower()
                            tref = alias_map.get(t_key)
                            if tref is not None and tref.fq_name is not None:
                                aggregated_tables.add(tref.fq_name)
                                found_table = True
                            k = next_k
                            continue
                        if tokens[k].kind == "WORD" and tokens[k].lower not in _SQL_KEYWORDS:
                            for tref in tables:
                                if tref.table_ir is not None and tokens[k].lower in {c.lower() for c in tref.table_ir.columns}:
                                    if tref.fq_name:
                                        aggregated_tables.add(tref.fq_name)
                                        found_table = True
                                    break
                        k += 1
                    if not found_table:
                        # e.g., COUNT(*) attaches to primary table(s)
                        for tref in tables:
                            if tref.fq_name:
                                aggregated_tables.add(tref.fq_name)
                    j = close + 1
                    continue
                j += 1

    def _verify_scope_columns(
        self,
        tokens: Sequence[SQLToken],
        sc: _QueryScope,
        cte_outputs: dict[str, set[str]],
        pii_map: dict[tuple[str, str], str],
        violations: list[GatekeeperViolation],
    ) -> None:
        """Verify all qualified and unqualified column references & block explicit PII deny refs."""
        if not sc.tables:
            return
        # Skip sub-tokens belonging to child subquery ranges
        child_ranges = [(c.start_tok, c.end_tok) for c in sc.child_scopes]

        def _in_child(idx: int) -> bool:
            return any(cs <= idx < ce for cs, ce in child_ranges)

        # Build set of all valid real column names across this scope's tables & CTEs
        # (SELECT aliases are only valid after WHERE, e.g. GROUP BY / HAVING / ORDER BY)
        scope_valid_cols: set[str] = set()
        col_to_tables: dict[str, list[_TableRef]] = {}
        for tref in sc.tables:
            if tref.table_ir is not None:
                for cname in tref.table_ir.columns:
                    cl = cname.lower()
                    scope_valid_cols.add(cl)
                    col_to_tables.setdefault(cl, []).append(tref)
            elif tref.is_cte_or_subquery:
                for cname in cte_outputs.get(tref.raw_name.lower(), set()):
                    scope_valid_cols.add(cname.lower())

        # Walk expression regions: SELECT list, JOIN ON, WHERE, GROUP BY, HAVING, ORDER BY
        # Skip table-declaration tokens inside FROM/JOIN target positions
        skip_indices: set[int] = set()
        if sc.from_kw_idx is not None:
            # Mark FROM / JOIN table-name and table-alias tokens as non-column positions
            p = sc.from_kw_idx + 1
            while p < sc.where_end_idx and tokens[p].lower not in _CLAUSE_STOP:
                if tokens[p].lower in ("on", "using"):
                    # Advance past ON expression without skipping it!
                    p += 1
                    depth = 0
                    while p < sc.where_end_idx:
                        if tokens[p].value == "(":
                            depth += 1
                        elif tokens[p].value == ")":
                            depth = max(0, depth - 1)
                        elif depth == 0 and (tokens[p].lower in (_CLAUSE_STOP | _JOIN_START) or tokens[p].value == ","):
                            break
                        p += 1
                    continue
                if tokens[p].value == "(":
                    close = _find_matching_paren(tokens, p, sc.where_end_idx)
                    for z in range(p, close + 1):
                        skip_indices.add(z)
                    p = close + 1
                    continue
                skip_indices.add(p)
                p += 1

        # Also skip alias tokens right after AS or trailing projection alias
        idx = sc.start_tok
        while idx < sc.end_tok:
            if idx in skip_indices or _in_child(idx):
                idx += 1
                continue
            tok = tokens[idx]
            if tok.lower == "as" and idx + 1 < sc.end_tok and tokens[idx + 1].kind == "WORD":
                idx += 2
                continue
            if tok.kind != "WORD":
                idx += 1
                continue

            # Qualified wildcard: alias.* or schema.table.*
            if idx + 2 < sc.end_tok and tokens[idx + 1].value == "." and tokens[idx + 2].value == "*":
                tref = sc.alias_map.get(tok.lower)
                if tref is None:
                    violations.append(
                        GatekeeperViolation(
                            check_name="catalog",
                            code="UNKNOWN_TABLE_ALIAS",
                            message=f"Unknown table/alias '{tok.value}' in '{tok.value}.*'.",
                            identifier=f"{tok.value}.*",
                        )
                    )
                idx += 3
                continue

            # Qualified reference: alias.col or schema.table.col
            if idx + 2 < sc.end_tok and tokens[idx + 1].value == "." and tokens[idx + 2].kind == "WORD":
                dotted, next_idx = _read_dotted(tokens, idx, sc.end_tok)
                # Handle schema.table.*
                if next_idx + 1 < sc.end_tok and tokens[next_idx].value == "." and tokens[next_idx + 1].value == "*":
                    tref = sc.alias_map.get(dotted.lower()) or sc.alias_map.get(dotted.split(".")[-1].lower())
                    if tref is None:
                        violations.append(
                            GatekeeperViolation(
                                check_name="catalog",
                                code="UNKNOWN_TABLE_ALIAS",
                                message=f"Unknown table/alias '{dotted}' in '{dotted}.*'.",
                                identifier=f"{dotted}.*",
                            )
                        )
                    idx = next_idx + 2
                    continue
                # Ignore schema.func(...)
                if next_idx < sc.end_tok and tokens[next_idx].value == "(":
                    idx = next_idx
                    continue
                parts = dotted.split(".")
                col_nm = parts[-1]
                tbl_key = ".".join(parts[:-1]).lower()
                tref = sc.alias_map.get(tbl_key)
                if tref is None:
                    # Also try matching short table name if schema.table was used
                    tref = sc.alias_map.get(parts[-2].lower())
                if tref is None:
                    violations.append(
                        GatekeeperViolation(
                            check_name="catalog",
                            code="UNKNOWN_TABLE_ALIAS",
                            message=f"Unknown table/alias '{'.'.join(parts[:-1])}' in '{dotted}'.",
                            identifier=dotted,
                        )
                    )
                elif tref.table_ir is not None:
                    if col_nm.lower() not in {c.lower() for c in tref.table_ir.columns}:
                        violations.append(
                            GatekeeperViolation(
                                check_name="catalog",
                                code="UNKNOWN_COLUMN",
                                message=f"Column '{col_nm}' does not exist on table '{tref.fq_name}'.",
                                identifier=f"{tref.fq_name}.{col_nm}",
                            )
                        )
                    elif tref.fq_name and pii_map.get((tref.fq_name.lower(), col_nm.lower())) == "deny":
                        violations.append(
                            GatekeeperViolation(
                                check_name="pii_policy",
                                code="PII_DENY_VIOLATION",
                                message=f"Access to PII-denied column '{tref.fq_name}.{col_nm}' is strictly forbidden.",
                                identifier=f"{tref.fq_name}.{col_nm}",
                            )
                        )
                elif tref.is_cte_or_subquery:
                    cte_cols = cte_outputs.get(tref.raw_name.lower(), set())
                    if cte_cols and col_nm.lower() not in cte_cols:
                        violations.append(
                            GatekeeperViolation(
                                check_name="catalog",
                                code="UNKNOWN_COLUMN",
                                message=f"Column '{col_nm}' not projected by CTE/subquery '{tref.raw_name}'.",
                                identifier=dotted,
                            )
                        )
                idx = next_idx
                continue

            # Unqualified identifier
            low = tok.lower
            if low in _SQL_KEYWORDS:
                idx += 1
                continue
            # Function call?
            if idx + 1 < sc.end_tok and tokens[idx + 1].value == "(":
                idx += 1
                continue
            # Implicit SELECT alias (e.g. `SUM(x) total_rev` right before `,` or `FROM`)
            if (
                sc.select_list_start <= idx < sc.select_list_end
                and idx > sc.select_list_start
                and tokens[idx - 1].value not in (",", "(", "+", "-", "*", "/")
                and tokens[idx - 1].lower not in ("select", "distinct", "all", "and", "or", "then", "else", "when", "case")
                and (idx + 1 == sc.select_list_end or tokens[idx + 1].value == ",")
            ):
                idx += 1
                continue

            # Must match a real column in this scope's tables or CTEs
            # (or a SELECT alias in post-WHERE clauses like GROUP BY / HAVING / ORDER BY)
            in_post_where = idx >= sc.where_end_idx
            is_valid_unqual = low in scope_valid_cols or (in_post_where and low in sc.select_aliases)
            if not is_valid_unqual:
                # Only allow if a CTE in scope has unknown output cols (e.g. SELECT *)
                has_opaque_cte = any(
                    t.is_cte_or_subquery and not cte_outputs.get(t.raw_name.lower())
                    for t in sc.tables
                )
                if not has_opaque_cte:
                    violations.append(
                        GatekeeperViolation(
                            check_name="catalog",
                            code="UNKNOWN_COLUMN",
                            message=f"Unqualified column '{tok.value}' does not exist in any table in scope.",
                            identifier=tok.value,
                        )
                    )
            else:
                # Check PII deny on unqualified column
                for tref in col_to_tables.get(low, ()):
                    if tref.fq_name and pii_map.get((tref.fq_name.lower(), low)) == "deny":
                        violations.append(
                            GatekeeperViolation(
                                check_name="pii_policy",
                                code="PII_DENY_VIOLATION",
                                message=f"Access to PII-denied column '{tref.fq_name}.{tok.value}' is strictly forbidden.",
                                identifier=f"{tref.fq_name}.{tok.value}",
                            )
                        )
            idx += 1

    def _plan_pii_edits(
        self,
        raw_sql: str,
        tokens: Sequence[SQLToken],
        sc: _QueryScope,
        pii_map: dict[tuple[str, str], str],
        canonical_dialect: str,
        edits: list[tuple[int, int, str]],
        pii_masked: list[str],
    ) -> None:
        if not pii_map or not sc.tables:
            return

        # Split top-level SELECT list items
        items: list[tuple[int, int]] = []
        curr = sc.select_list_start
        depth = 0
        for idx in range(sc.select_list_start, sc.select_list_end):
            if tokens[idx].value == "(":
                depth += 1
            elif tokens[idx].value == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and tokens[idx].value == ",":
                items.append((curr, idx))
                curr = idx + 1
        if curr < sc.select_list_end:
            items.append((curr, sc.select_list_end))

        for s_i, e_i in items:
            if s_i >= e_i:
                continue
            # Case 1: SELECT *
            if e_i - s_i == 1 and tokens[s_i].value == "*":
                needs_expand = any(
                    t.table_ir is not None
                    and any(
                        (t.fq_name.lower(), c.lower()) in pii_map
                        for c in t.table_ir.columns
                    )
                    for t in sc.tables
                    if t.fq_name
                )
                if needs_expand:
                    expanded: list[str] = []
                    for tref in sc.tables:
                        if tref.table_ir is None or tref.fq_name is None:
                            expanded.append(f"{tref.alias}.*")
                            continue
                        for cname in tref.table_ir.columns:
                            act = pii_map.get((tref.fq_name.lower(), cname.lower()))
                            if act == "deny":
                                continue
                            col_ref = f"{tref.alias}.{cname}"
                            if act == "mask":
                                expanded.append(f"{_mask_expr(col_ref, canonical_dialect)} AS {cname}")
                                pii_masked.append(f"{tref.fq_name}.{cname}")
                            else:
                                expanded.append(col_ref)
                    if expanded:
                        edits.append((tokens[s_i].start, tokens[s_i].end, ", ".join(expanded)))
                continue

            # Case 2: SELECT alias.*
            if (
                e_i - s_i == 3
                and tokens[s_i].kind == "WORD"
                and tokens[s_i + 1].value == "."
                and tokens[s_i + 2].value == "*"
            ):
                tref = sc.alias_map.get(tokens[s_i].lower)
                if tref is not None and tref.table_ir is not None and tref.fq_name is not None:
                    has_pii = any(
                        (tref.fq_name.lower(), c.lower()) in pii_map
                        for c in tref.table_ir.columns
                    )
                    if has_pii:
                        expanded = []
                        for cname in tref.table_ir.columns:
                            act = pii_map.get((tref.fq_name.lower(), cname.lower()))
                            if act == "deny":
                                continue
                            col_ref = f"{tref.alias}.{cname}"
                            if act == "mask":
                                expanded.append(f"{_mask_expr(col_ref, canonical_dialect)} AS {cname}")
                                pii_masked.append(f"{tref.fq_name}.{cname}")
                            else:
                                expanded.append(col_ref)
                        if expanded:
                            edits.append((tokens[s_i].start, tokens[e_i - 1].end, ", ".join(expanded)))
                continue

            # Case 3: Direct masked column projection in SELECT item (e.g. `c.email` or `email AS e`)
            expr_end = e_i
            explicit_alias: str | None = None
            if e_i - s_i >= 2 and tokens[e_i - 2].lower == "as" and tokens[e_i - 1].kind == "WORD":
                explicit_alias = tokens[e_i - 1].value
                expr_end = e_i - 2

            if expr_end - s_i == 1 and tokens[s_i].kind == "WORD":
                col_low = tokens[s_i].lower
                for tref in sc.tables:
                    if tref.fq_name and pii_map.get((tref.fq_name.lower(), col_low)) == "mask":
                        alias_out = explicit_alias or tokens[s_i].value
                        masked = f"{_mask_expr(tokens[s_i].value, canonical_dialect)} AS {alias_out}"
                        edits.append((tokens[s_i].start, tokens[e_i - 1].end, masked))
                        pii_masked.append(f"{tref.fq_name}.{tokens[s_i].value}")
                        break
            elif (
                expr_end - s_i >= 3
                and tokens[s_i].kind == "WORD"
                and tokens[s_i + 1].value == "."
            ):
                dotted, next_i = _read_dotted(tokens, s_i, expr_end)
                if next_i == expr_end:
                    parts = dotted.split(".")
                    col_nm = parts[-1]
                    tref = sc.alias_map.get(".".join(parts[:-1]).lower()) or sc.alias_map.get(parts[-2].lower())
                    if tref and tref.fq_name and pii_map.get((tref.fq_name.lower(), col_nm.lower())) == "mask":
                        alias_out = explicit_alias or col_nm
                        masked = f"{_mask_expr(dotted, canonical_dialect)} AS {alias_out}"
                        edits.append((tokens[s_i].start, tokens[e_i - 1].end, masked))
                        pii_masked.append(f"{tref.fq_name}.{col_nm}")

    @staticmethod
    def _apply_edits(text: str, edits: Sequence[tuple[int, int, str]]) -> str:
        if not edits:
            return text
        # Apply from right to left so character offsets remain exact
        out = text
        for start, end, repl in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
            out = out[:start] + repl + out[end:]
        return out

    @staticmethod
    def _enforce_outer_limit(
        sql: str, canonical_dialect: str, row_cap: int
    ) -> tuple[str, bool]:
        """Inject dialect-native outer row limit ONLY if the outermost query lacks one."""
        toks = tokenize_sql(sql)
        if not toks:
            return sql, False

        # Walk top-level tokens AFTER any WITH CTEs (depth == 0)
        i = 0
        n = len(toks)
        if toks[0].lower == "with":
            i = 1
            if i < n and toks[i].lower == "recursive":
                i += 1
            while i < n:
                if toks[i].value == "(":
                    i = _find_matching_paren(toks, i, n) + 1
                    if i < n and toks[i].value == ",":
                        i += 1
                        continue
                    if i < n and toks[i].lower == "select":
                        break
                else:
                    if toks[i].lower == "select":
                        break
                    i += 1

        outer_select_idx = i
        depth = 0
        has_outer_limit = False
        for k in range(outer_select_idx, n):
            if toks[k].value == "(":
                depth += 1
            elif toks[k].value == ")":
                depth = max(0, depth - 1)
            elif depth == 0:
                if toks[k].lower == "limit":
                    has_outer_limit = True
                    break
                if toks[k].lower == "fetch" and k + 1 < n and toks[k + 1].lower in ("first", "next"):
                    has_outer_limit = True
                    break
                if k == outer_select_idx + 1 and toks[k].lower == "top":
                    has_outer_limit = True
                    break
                if k == outer_select_idx + 2 and toks[outer_select_idx + 1].lower == "distinct" and toks[k].lower == "top":
                    has_outer_limit = True
                    break

        if has_outer_limit:
            return sql, False

        if canonical_dialect == "mssql":
            # Insert TOP N immediately after outer SELECT (and optional DISTINCT)
            insert_tok = outer_select_idx
            if insert_tok + 1 < n and toks[insert_tok + 1].lower in ("distinct", "all"):
                insert_tok += 1
            pos = toks[insert_tok].end
            return f"{sql[:pos]} TOP {row_cap}{sql[pos:]}", True
        if canonical_dialect == "oracle":
            return f"{sql.rstrip()} FETCH FIRST {row_cap} ROWS ONLY", True
        return f"{sql.rstrip()} LIMIT {row_cap}", True


__all__ = [
    "GatekeeperViolation",
    "GatekeeperResult",
    "HardenedSQLASTGatekeeper",
]
