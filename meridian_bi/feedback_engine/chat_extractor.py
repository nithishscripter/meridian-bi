"""Lineage-Driven Chat-to-MDL Extractor & Golden SQL Promoter.

Implements Phase 2.3 #2:
  - Uses ``sqlglot.parse_one`` + ``sqlglot.optimizer.qualify`` + ``sqlglot.lineage.lineage``
    when ``sqlglot`` is installed, and a genuine tokenizer + balanced-parenthesis
    CTE-aware SQL AST parser fallback when running in zero-dependency mode.
  - Correctly parses nested aggregate expressions such as
    ``SUM(o.amount - COALESCE(o.discount, 0))`` and traces column & join-key lineage through CTEs.
  - Matches the SQL's ACTUAL ``JOIN ... ON`` edges (including polymorphic discriminators)
    directly against ``SteinerJoinGraph.edges`` — NEVER calling ``resolve_join_plan`` to
    guess joins and accidentally swapping role aliases (e.g. billing vs shipping).
  - Strips injected RLS predicates (``tenant_id = ...`` / ``:bound_tenant_id``) when
    extracting ``WHERE`` predicates into a ``SegmentSpec`` + structured ``filter_ast_json``.
  - Emits a validated ``MetricSpec``, optional ``SegmentSpec``, and ``GoldenSQLSpec``
    ready for Channel 4 Golden SQL retrieval indexing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.feedback_engine.models import (
    FeedbackEvent,
    FeedbackEventType,
    FeedbackTargetKind,
)
from meridian_bi.feedback_engine.store import FeedbackRepository, new_id
from meridian_bi.schema_ir.models import CanonicalSchemaIR, RelationshipEdge, TableIR

if TYPE_CHECKING:
    from meridian_bi.join_graph.steiner_engine import SteinerJoinGraph
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantic_layer.models import (
    ComposableMDL,
    GoldenSQLSpec,
    MetricSpec,
    SegmentSpec,
)

try:  # Optional real sqlglot AST & lineage engine
    import sqlglot as _sqlglot  # type: ignore[import-not-found]
    from sqlglot import exp as _sg_exp  # type: ignore[import-not-found]
    from sqlglot.lineage import lineage as _sg_lineage  # type: ignore[import-not-found]
    from sqlglot.optimizer.qualify import qualify as _sg_qualify  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - stdlib AST fallback
    _sqlglot = None
    _sg_exp = None
    _sg_lineage = None
    _sg_qualify = None


_AGG_FUNCS = frozenset({"sum", "count", "avg", "min", "max"})
_SQL_KW = frozenset(
    {
        "select", "distinct", "from", "where", "join", "inner", "left", "right", "full",
        "outer", "cross", "on", "using", "group", "by", "having", "order", "limit",
        "offset", "fetch", "first", "rows", "only", "as", "and", "or", "not", "in",
        "is", "null", "true", "false", "between", "like", "ilike", "case", "when",
        "then", "else", "end", "with", "recursive", "union", "all", "intersect",
        "except", "cast", "coalesce", "nullif", "over", "partition", "asc", "desc",
        "top", "filter", "sum", "count", "avg", "min", "max", "round", "abs",
    }
)
_CLAUSE_STOP = frozenset({"where", "group", "having", "order", "limit", "offset", "fetch", "union", "intersect", "except"})


@dataclass(frozen=True)
class SQLToken:
    kind: str  # "WORD", "STRING", "NUMBER", "PARAM", "OP", "PUNCT"
    value: str
    start: int
    end: int

    @property
    def upper(self) -> str:
        return self.value.upper()

    @property
    def lower(self) -> str:
        return self.value.lower()


def tokenize_sql(sql: str) -> list[SQLToken]:
    """Lex SQL into structured tokens while preserving strings, comments, quoted idents, and bind params."""
    tokens: list[SQLToken] = []
    n = len(sql)
    i = 0
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch == "'":
            j = i + 1
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            tokens.append(SQLToken("STRING", sql[i:j], i, j))
            i = j
            continue
        if ch in ('"', "`", "["):
            close = "]" if ch == "[" else ch
            j = i + 1
            while j < n and sql[j] != close:
                j += 1
            j = min(n, j + 1)
            tokens.append(SQLToken("WORD", sql[i + 1 : j - 1], i, j))
            i = j
            continue
        if ch == ":" and i + 1 < n and (sql[i + 1].isalpha() or sql[i + 1] == "_"):
            j = i + 2
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            tokens.append(SQLToken("PARAM", sql[i:j], i, j))
            i = j
            continue
        if ch == "$" and i + 1 < n and sql[i + 1].isdigit():
            j = i + 2
            while j < n and sql[j].isdigit():
                j += 1
            tokens.append(SQLToken("PARAM", sql[i:j], i, j))
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and (sql[j].isdigit() or (sql[j] == "." and j + 1 < n and sql[j + 1].isdigit())):
                j += 1
            tokens.append(SQLToken("NUMBER", sql[i:j], i, j))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            tokens.append(SQLToken("WORD", sql[i:j], i, j))
            i = j
            continue
        if i + 1 < n and sql[i : i + 2] in ("<>", "!=", "<=", ">=", "||", "::"):
            tokens.append(SQLToken("OP", sql[i : i + 2], i, i + 2))
            i += 2
            continue
        if ch in ("(", ")", ",", ".", ";"):
            tokens.append(SQLToken("PUNCT", ch, i, i + 1))
            i += 1
            continue
        tokens.append(SQLToken("OP", ch, i, i + 1))
        i += 1
    return tokens


def _find_matching_paren(tokens: Sequence[SQLToken], open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(tokens)):
        if tokens[idx].value == "(":
            depth += 1
        elif tokens[idx].value == ")":
            depth -= 1
            if depth == 0:
                return idx
    return len(tokens) - 1


def _split_top_level(tokens: Sequence[SQLToken], sep_value: str) -> list[list[SQLToken]]:
    parts: list[list[SQLToken]] = []
    curr: list[SQLToken] = []
    depth = 0
    sep_l = sep_value.lower()
    for tok in tokens:
        if tok.value == "(":
            depth += 1
        elif tok.value == ")":
            depth = max(0, depth - 1)
        if depth == 0 and tok.lower == sep_l:
            if curr:
                parts.append(curr)
                curr = []
            continue
        curr.append(tok)
    if curr:
        parts.append(curr)
    return parts


@dataclass
class _ParsedJoin:
    right_table: str
    right_alias: str
    on_tokens: list[SQLToken] = field(default_factory=list)


@dataclass
class _ParsedSelectScope:
    select_items: list[tuple[list[SQLToken], str | None]] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)
    base_tables: list[tuple[str, str]] = field(default_factory=list)
    joins: list[_ParsedJoin] = field(default_factory=list)
    where_tokens: list[SQLToken] = field(default_factory=list)
    ctes: dict[str, "_ParsedSelectScope"] = field(default_factory=dict)


def _read_dotted_ident(tokens: Sequence[SQLToken], start: int) -> tuple[str, int]:
    parts = [tokens[start].value]
    idx = start + 1
    while idx + 1 < len(tokens) and tokens[idx].value == "." and tokens[idx + 1].kind == "WORD":
        parts.append(tokens[idx + 1].value)
        idx += 2
    return ".".join(parts), idx


def _parse_select_scope(sql: str, tokens: Sequence[SQLToken]) -> _ParsedSelectScope:
    scope = _ParsedSelectScope()
    n = len(tokens)
    i = 0

    while n >= 2 and tokens[0].value == "(" and _find_matching_paren(tokens, 0) == n - 1:
        tokens = tokens[1:-1]
        n = len(tokens)

    if i < n and tokens[i].lower == "with":
        i += 1
        if i < n and tokens[i].lower == "recursive":
            i += 1
        while i < n:
            if tokens[i].kind != "WORD":
                break
            cte_name = tokens[i].value
            i += 1
            if i < n and tokens[i].value == "(":
                i = _find_matching_paren(tokens, i) + 1
            if i < n and tokens[i].lower == "as":
                i += 1
            if i < n and tokens[i].lower in ("materialized", "not"):
                i += 1
                if i < n and tokens[i].lower == "materialized":
                    i += 1
            if i < n and tokens[i].value == "(":
                close = _find_matching_paren(tokens, i)
                cte_body = tokens[i + 1 : close]
                scope.ctes[cte_name.lower()] = _parse_select_scope(sql, cte_body)
                i = close + 1
            if i < n and tokens[i].value == ",":
                i += 1
                continue
            break

    while i < n and tokens[i].lower != "select":
        i += 1
    if i >= n:
        return scope
    i += 1
    if i < n and tokens[i].lower == "distinct":
        i += 1

    sel_start = i
    depth = 0
    while i < n:
        if tokens[i].value == "(":
            depth += 1
        elif tokens[i].value == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and tokens[i].lower == "from":
            break
        i += 1
    sel_tokens = tokens[sel_start:i]
    for item in _split_top_level(sel_tokens, ","):
        alias: str | None = None
        expr_toks = list(item)
        if len(expr_toks) >= 2 and expr_toks[-2].lower == "as" and expr_toks[-1].kind == "WORD":
            alias = expr_toks[-1].value
            expr_toks = expr_toks[:-2]
        elif (
            len(expr_toks) >= 2
            and expr_toks[-1].kind == "WORD"
            and expr_toks[-1].lower not in _SQL_KW
            and expr_toks[-2].value != "."
            and expr_toks[-2].kind != "OP"
        ):
            alias = expr_toks[-1].value
            expr_toks = expr_toks[:-1]
        scope.select_items.append((expr_toks, alias))

    if i >= n or tokens[i].lower != "from":
        return scope
    i += 1

    def _consume_table_ref(pos: int) -> tuple[str | None, str | None, int]:
        if pos >= n:
            return None, None, pos
        if tokens[pos].value == "(":
            close = _find_matching_paren(tokens, pos)
            sub_scope = _parse_select_scope(sql, tokens[pos + 1 : close])
            pos = close + 1
            alias = f"__subq_{pos}"
            if pos < n and tokens[pos].lower == "as":
                pos += 1
            if pos < n and tokens[pos].kind == "WORD" and tokens[pos].lower not in (_CLAUSE_STOP | {"on", "join", "inner", "left", "right", "full", "outer", "cross"}):
                alias = tokens[pos].value
                pos += 1
            scope.ctes[alias.lower()] = sub_scope
            return alias, alias, pos
        if tokens[pos].kind == "WORD":
            raw_tbl, pos = _read_dotted_ident(tokens, pos)
            alias = raw_tbl.split(".")[-1]
            if pos < n and tokens[pos].lower == "as":
                pos += 1
                if pos < n and tokens[pos].kind == "WORD":
                    alias = tokens[pos].value
                    pos += 1
            elif (
                pos < n
                and tokens[pos].kind == "WORD"
                and tokens[pos].lower not in (_CLAUSE_STOP | {"on", "using", "join", "inner", "left", "right", "full", "outer", "cross"})
            ):
                alias = tokens[pos].value
                pos += 1
            return raw_tbl, alias, pos
        return None, None, pos + 1

    raw_t, alias_t, i = _consume_table_ref(i)
    if raw_t and alias_t:
        scope.base_tables.append((raw_t, alias_t))
        scope.aliases[alias_t.lower()] = raw_t
        scope.aliases[raw_t.split(".")[-1].lower()] = raw_t
        scope.aliases[raw_t.lower()] = raw_t

    while i < n:
        tlow = tokens[i].lower
        if tlow in _CLAUSE_STOP:
            break
        if tokens[i].value == ",":
            i += 1
            rt, at, i = _consume_table_ref(i)
            if rt and at:
                scope.base_tables.append((rt, at))
                scope.aliases[at.lower()] = rt
                scope.aliases[rt.split(".")[-1].lower()] = rt
                scope.aliases[rt.lower()] = rt
            continue
        if tlow in ("inner", "left", "right", "full", "outer", "cross", "join"):
            while i < n and tokens[i].lower in ("inner", "left", "right", "full", "outer", "cross"):
                i += 1
            if i < n and tokens[i].lower == "join":
                i += 1
            rt, at, i = _consume_table_ref(i)
            on_toks: list[SQLToken] = []
            if i < n and tokens[i].lower == "on":
                i += 1
                depth = 0
                on_start = i
                while i < n:
                    if tokens[i].value == "(":
                        depth += 1
                    elif tokens[i].value == ")":
                        depth = max(0, depth - 1)
                    elif depth == 0 and tokens[i].lower in (
                        _CLAUSE_STOP | {"inner", "left", "right", "full", "outer", "cross", "join"}
                    ):
                        break
                    i += 1
                on_toks = list(tokens[on_start:i])
            if rt and at:
                scope.base_tables.append((rt, at))
                scope.aliases[at.lower()] = rt
                scope.aliases[rt.split(".")[-1].lower()] = rt
                scope.aliases[rt.lower()] = rt
                scope.joins.append(_ParsedJoin(right_table=rt, right_alias=at, on_tokens=on_toks))
            continue
        i += 1

    if i < n and tokens[i].lower == "where":
        i += 1
        w_start = i
        depth = 0
        while i < n:
            if tokens[i].value == "(":
                depth += 1
            elif tokens[i].value == ")":
                depth = max(0, depth - 1)
            elif depth == 0 and tokens[i].lower in (_CLAUSE_STOP - {"where"}):
                break
            i += 1
        scope.where_tokens = list(tokens[w_start:i])

    return scope


class UnmatchedJoinCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_table: str
    target_table: str
    join_pairs: list[tuple[str, str]] = Field(default_factory=list)
    predicate_clause: str | None = None


class ExtractedMDLPromotion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: MetricSpec
    segment: SegmentSpec | None = None
    golden_sql: GoldenSQLSpec
    extracted_column_refs: list[str] = Field(default_factory=list)
    extracted_join_pins: list[str] = Field(default_factory=list)
    tables_used: list[str] = Field(default_factory=list)
    unmatched_join_candidates: list[UnmatchedJoinCandidate] = Field(default_factory=list)
    filter_ast_json: dict[str, Any] | None = None


class ChatToMDLExtractor:
    """Extracts validated Layer 2 MetricSpec, SegmentSpec, and GoldenSQLSpec from verified SQL."""

    def __init__(self, rls_columns: Sequence[str] = ("tenant_id", "org_id", "organization_id")) -> None:
        self._rls_cols = {c.lower() for c in rls_columns}

    def extract(
        self,
        *,
        name: str,
        metric_id: str,
        question: str,
        verified_sql: str,
        dialect: str,
        schema_ir: CanonicalSchemaIR | Any,
        graph: SteinerJoinGraph | Any,
        base_entity: str | None = None,
        promoted_from_query_id: str | None = None,
        synonyms: Sequence[str] = (),
    ) -> ExtractedMDLPromotion:
        from meridian_bi.relation_engine.discovery import ensure_canonical_ir

        ir = ensure_canonical_ir(schema_ir)
        steiner: SteinerJoinGraph = (
            graph.to_steiner_graph() if hasattr(graph, "to_steiner_graph") else graph
        )

        by_fq: dict[str, TableIR] = {fq.lower(): t for fq, t in ir.tables.items()}
        by_short: dict[str, TableIR] = {t.table_name.lower(): t for t in ir.tables.values()}

        def resolve_table(raw: str) -> TableIR | None:
            low = raw.strip().lower()
            return by_fq.get(low) or by_short.get(low.split(".")[-1])

        tokens = tokenize_sql(verified_sql)
        root_scope = _parse_select_scope(verified_sql, tokens)

        cte_col_map: dict[str, dict[str, tuple[list[SQLToken], _ParsedSelectScope]]] = {}
        for cte_name, cscope in root_scope.ctes.items():
            cmap: dict[str, tuple[list[SQLToken], _ParsedSelectScope]] = {}
            for expr_toks, alias in cscope.select_items:
                if alias:
                    cmap[alias.lower()] = (expr_toks, cscope)
                elif expr_toks and expr_toks[-1].kind == "WORD":
                    cmap[expr_toks[-1].lower] = (expr_toks, cscope)
            cte_col_map[cte_name] = cmap

        def _extract_col_refs_from_tokens(
            toks: Sequence[SQLToken],
            scope: _ParsedSelectScope,
            visited_ctes: set[str] | None = None,
        ) -> list[str]:
            visited = set(visited_ctes or ())
            refs: list[str] = []
            idx = 0
            while idx < len(toks):
                tok = toks[idx]
                if tok.kind == "WORD":
                    if idx + 2 < len(toks) and toks[idx + 1].value == "." and toks[idx + 2].kind == "WORD":
                        dotted, next_idx = _read_dotted_ident(toks, idx)
                        parts = dotted.split(".")
                        col_name = parts[-1]
                        tbl_key = ".".join(parts[:-1]).lower()
                        raw_target = scope.aliases.get(tbl_key, ".".join(parts[:-1]))
                        if raw_target.lower() in cte_col_map and raw_target.lower() not in visited:
                            sub_entry = cte_col_map[raw_target.lower()].get(col_name.lower())
                            if sub_entry is not None:
                                refs.extend(
                                    _extract_col_refs_from_tokens(
                                        sub_entry[0], sub_entry[1], visited | {raw_target.lower()}
                                    )
                                )
                        else:
                            t_obj = resolve_table(raw_target)
                            if t_obj is not None and col_name.lower() in {c.lower() for c in t_obj.columns}:
                                real_col = next(c for c in t_obj.columns if c.lower() == col_name.lower())
                                refs.append(f"{t_obj.fq_name}.{real_col}")
                        idx = next_idx
                        continue
                    if tok.lower not in _SQL_KW:
                        is_func = idx + 1 < len(toks) and toks[idx + 1].value == "("
                        if not is_func:
                            resolved_via_cte = False
                            for raw_t, _ in scope.base_tables:
                                if raw_t.lower() in cte_col_map and raw_t.lower() not in visited:
                                    sub_entry = cte_col_map[raw_t.lower()].get(tok.lower)
                                    if sub_entry is not None:
                                        refs.extend(
                                            _extract_col_refs_from_tokens(
                                                sub_entry[0], sub_entry[1], visited | {raw_t.lower()}
                                            )
                                        )
                                        resolved_via_cte = True
                                        break
                            if not resolved_via_cte:
                                for raw_t, _ in scope.base_tables:
                                    t_obj = resolve_table(raw_t)
                                    if t_obj is not None and tok.lower in {c.lower() for c in t_obj.columns}:
                                        real_col = next(c for c in t_obj.columns if c.lower() == tok.lower)
                                        refs.append(f"{t_obj.fq_name}.{real_col}")
                                        break
                idx += 1
            return list(dict.fromkeys(refs))

        def _rewrite_expr_with_lineage(
            toks: Sequence[SQLToken],
            scope: _ParsedSelectScope,
            visited_ctes: set[str] | None = None,
        ) -> str:
            visited = set(visited_ctes or ())
            out: list[str] = []
            idx = 0
            while idx < len(toks):
                tok = toks[idx]
                if tok.kind == "WORD" and idx + 2 < len(toks) and toks[idx + 1].value == "." and toks[idx + 2].kind == "WORD":
                    dotted, next_idx = _read_dotted_ident(toks, idx)
                    parts = dotted.split(".")
                    col_name = parts[-1]
                    tbl_key = ".".join(parts[:-1]).lower()
                    raw_target = scope.aliases.get(tbl_key, ".".join(parts[:-1]))
                    if raw_target.lower() in cte_col_map and raw_target.lower() not in visited:
                        sub_entry = cte_col_map[raw_target.lower()].get(col_name.lower())
                        if sub_entry is not None:
                            inlined = _rewrite_expr_with_lineage(
                                sub_entry[0], sub_entry[1], visited | {raw_target.lower()}
                            )
                            out.append(f"({inlined})")
                            idx = next_idx
                            continue
                    t_obj = resolve_table(raw_target)
                    if t_obj is not None and col_name.lower() in {c.lower() for c in t_obj.columns}:
                        real_col = next(c for c in t_obj.columns if c.lower() == col_name.lower())
                        out.append(f"{t_obj.fq_name}.{real_col}")
                    else:
                        out.append(dotted)
                    idx = next_idx
                    continue
                if tok.kind == "WORD" and tok.lower not in _SQL_KW and not (idx + 1 < len(toks) and toks[idx + 1].value == "("):
                    replaced = False
                    for raw_t, _ in scope.base_tables:
                        if raw_t.lower() in cte_col_map and raw_t.lower() not in visited:
                            sub_entry = cte_col_map[raw_t.lower()].get(tok.lower)
                            if sub_entry is not None:
                                inlined = _rewrite_expr_with_lineage(
                                    sub_entry[0], sub_entry[1], visited | {raw_t.lower()}
                                )
                                out.append(f"({inlined})")
                                replaced = True
                                break
                    if not replaced:
                        for raw_t, _ in scope.base_tables:
                            t_obj = resolve_table(raw_t)
                            if t_obj is not None and tok.lower in {c.lower() for c in t_obj.columns}:
                                real_col = next(c for c in t_obj.columns if c.lower() == tok.lower)
                                out.append(f"{t_obj.fq_name}.{real_col}")
                                replaced = True
                                break
                    if not replaced:
                        out.append(tok.value)
                    idx += 1
                    continue
                out.append(tok.value)
                idx += 1

            text = ""
            for i_tok, part in enumerate(out):
                if i_tok == 0:
                    text = part
                elif part in (",", ")") or out[i_tok - 1] == "(":
                    text += part
                elif part == "(" and out[i_tok - 1].replace("_", "").isalnum() and out[i_tok - 1].lower() not in ("and", "or", "in", "not"):
                    text += part
                else:
                    text += " " + part
            return text.strip()

        agg_expr_toks: list[SQLToken] | None = None
        agg_scope: _ParsedSelectScope = root_scope
        agg_kind = "custom"

        def _has_agg(toks: Sequence[SQLToken]) -> str | None:
            for j, t in enumerate(toks):
                if t.kind == "WORD" and t.lower in _AGG_FUNCS and j + 1 < len(toks) and toks[j + 1].value == "(":
                    return t.lower
            return None

        for expr_toks, _alias in root_scope.select_items:
            found = _has_agg(expr_toks)
            if found:
                agg_expr_toks = expr_toks
                agg_scope = root_scope
                agg_kind = found
                break
        if agg_expr_toks is None:
            for cscope in root_scope.ctes.values():
                for expr_toks, _alias in cscope.select_items:
                    found = _has_agg(expr_toks)
                    if found:
                        agg_expr_toks = expr_toks
                        agg_scope = cscope
                        agg_kind = found
                        break
                if agg_expr_toks is not None:
                    break
        if agg_expr_toks is None:
            raise ValueError(
                "Verified SQL does not contain an aggregate expression (SUM/COUNT/AVG/MIN/MAX) to promote."
            )

        metric_col_refs = _extract_col_refs_from_tokens(agg_expr_toks, agg_scope)
        if _sqlglot is not None and _sg_lineage is not None and _sg_exp is not None:
            try:
                sg_schema: dict[str, dict[str, str]] = {}
                for _fq, t in ir.tables.items():
                    sg_schema[t.table_name] = {c: col.raw_type for c, col in t.columns.items()}
                ast = _sqlglot.parse_one(verified_sql, read=dialect)
                if _sg_qualify is not None:
                    ast = _sg_qualify(ast, schema=sg_schema, dialect=dialect)
                for sel in ast.selects:
                    if list(sel.find_all(_sg_exp.AggFunc)):
                        node = _sg_lineage(sel.alias_or_name, sql=ast, schema=sg_schema, dialect=dialect)
                        for leaf in node.walk():
                            if isinstance(leaf.expression, _sg_exp.Table):
                                t_obj = resolve_table(leaf.expression.name)
                                col_nm = leaf.name.split(".")[-1]
                                if t_obj is not None and col_nm.lower() in {c.lower() for c in t_obj.columns}:
                                    real_c = next(c for c in t_obj.columns if c.lower() == col_nm.lower())
                                    ref = f"{t_obj.fq_name}.{real_c}"
                                    if ref not in metric_col_refs:
                                        metric_col_refs.append(ref)
            except Exception:
                pass

        formula_sql = _rewrite_expr_with_lineage(agg_expr_toks, agg_scope)

        all_scopes = [root_scope, *root_scope.ctes.values()]
        matched_join_pins: list[str] = []
        unmatched_joins: list[UnmatchedJoinCandidate] = []
        tables_used_set: set[str] = set()

        for sc in all_scopes:
            for raw_t, _ in sc.base_tables:
                t_obj = resolve_table(raw_t)
                if t_obj is not None:
                    tables_used_set.add(t_obj.fq_name)
            for jn in sc.joins:
                pairs, pred_clause = self._parse_on_clause(
                    jn.on_tokens, sc, resolve_table, _extract_col_refs_from_tokens
                )
                if not pairs:
                    continue
                edge = self._match_edge_in_graph(steiner, pairs, pred_clause)
                if edge is not None:
                    if edge.edge_name not in matched_join_pins:
                        matched_join_pins.append(edge.edge_name)
                    tables_used_set.add(edge.source_table)
                    tables_used_set.add(edge.target_table)
                else:
                    t1, _c1, t2, _c2 = pairs[0]
                    unmatched_joins.append(
                        UnmatchedJoinCandidate(
                            source_table=t1,
                            target_table=t2,
                            join_pairs=[(p[1], p[3]) for p in pairs],
                            predicate_clause=pred_clause,
                        )
                    )

        business_conjuncts: list[str] = []
        filter_col_refs: list[str] = []
        filter_ast_nodes: list[dict[str, Any]] = []

        for sc in all_scopes:
            if not sc.where_tokens:
                continue
            for conj_toks in _split_top_level(sc.where_tokens, "and"):
                if self._is_rls_predicate(conj_toks):
                    continue
                conj_refs = _extract_col_refs_from_tokens(conj_toks, sc)
                conj_sql = _rewrite_expr_with_lineage(conj_toks, sc)
                if conj_sql and conj_sql not in business_conjuncts:
                    business_conjuncts.append(conj_sql)
                    filter_col_refs.extend(conj_refs)
                    filter_ast_nodes.append({"sql": conj_sql, "column_refs": conj_refs})

        filter_col_refs = list(dict.fromkeys(filter_col_refs))
        all_col_refs = list(dict.fromkeys(metric_col_refs + filter_col_refs))
        for cref in all_col_refs:
            tbl_part = ".".join(cref.split(".")[:-1])
            t_obj = resolve_table(tbl_part)
            if t_obj is not None:
                tables_used_set.add(t_obj.fq_name)
        tables_used = sorted(tables_used_set)

        entity_id = base_entity
        if not entity_id:
            if metric_col_refs:
                first_tbl = ".".join(metric_col_refs[0].split(".")[:-1])
                entity_id = first_tbl.split(".")[-1].lower()
            elif tables_used:
                entity_id = tables_used[0].split(".")[-1].lower()
            else:
                entity_id = "entity"

        segment_spec: SegmentSpec | None = None
        filter_ast_json: dict[str, Any] | None = None
        if business_conjuncts and filter_col_refs:
            seg_id = f"{metric_id}_filter"
            filter_sql = " AND ".join(business_conjuncts)
            filter_ast_json = {"op": "AND", "predicates": filter_ast_nodes}
            segment_spec = SegmentSpec(
                segment_id=seg_id,
                display_name=f"{name} Filter",
                entity_id=entity_id,
                filter_sql=filter_sql,
                column_refs=filter_col_refs,
                join_pins=list(matched_join_pins),
                description=f"Auto-extracted business filter from verified chat SQL for '{name}'.",
            )

        metric_spec = MetricSpec(
            metric_id=metric_id,
            display_name=name,
            entity_id=entity_id,
            expression_sql=formula_sql,
            column_refs=metric_col_refs,
            base_segments=[segment_spec.segment_id] if segment_spec else [],
            join_pins=list(matched_join_pins),
            synonyms=list(synonyms),
            aggregation_kind=agg_kind if agg_kind in ("sum", "count", "avg", "min", "max") else "custom",  # type: ignore[arg-type]
            description=f"Promoted from verified chat SQL: {question}",
        )

        golden_col_refs = list(all_col_refs)
        for expr_toks, _alias in root_scope.select_items:
            for r in _extract_col_refs_from_tokens(expr_toks, root_scope):
                if r not in golden_col_refs:
                    golden_col_refs.append(r)

        golden_spec = GoldenSQLSpec(
            golden_id=f"golden_{metric_id}",
            question=question,
            sql=verified_sql.strip(),
            dialect=dialect,
            tables_used=tables_used or [f"public.{entity_id}"],
            column_refs=golden_col_refs or metric_col_refs,
            join_pins=list(matched_join_pins),
        )

        return ExtractedMDLPromotion(
            metric=metric_spec,
            segment=segment_spec,
            golden_sql=golden_spec,
            extracted_column_refs=golden_col_refs,
            extracted_join_pins=list(matched_join_pins),
            tables_used=tables_used,
            unmatched_join_candidates=unmatched_joins,
            filter_ast_json=filter_ast_json,
        )

    def promote_into_mdl(
        self,
        ctx: TenantContext,
        mdl: ComposableMDL,
        promotion: ExtractedMDLPromotion,
        *,
        store: FeedbackRepository | None = None,
        actor_id: str = "analyst",
        promote_metric: bool = True,
        promote_golden: bool = True,
    ) -> ComposableMDL:
        if promotion.segment is not None and promote_metric:
            mdl.segments[promotion.segment.segment_id] = promotion.segment
        if promote_metric:
            mdl.metrics[promotion.metric.metric_id] = promotion.metric
        if promote_golden:
            mdl.golden_sqls[promotion.golden_sql.golden_id] = promotion.golden_sql
        mdl.mdl_version += 1

        if store is not None:
            if promote_metric:
                store.append_event(
                    ctx,
                    FeedbackEvent(
                        event_id=new_id("evt"),
                        tenant_id=ctx.tenant_id,
                        actor_id=actor_id,
                        event_type=FeedbackEventType.CHAT_PROMOTED_TO_MDL,
                        target_kind=FeedbackTargetKind.METRIC,
                        target_id=promotion.metric.metric_id,
                        payload={
                            "column_refs": promotion.extracted_column_refs,
                            "join_pins": promotion.extracted_join_pins,
                            "segment_id": promotion.segment.segment_id if promotion.segment else None,
                        },
                    ),
                )
            if promote_golden:
                store.append_event(
                    ctx,
                    FeedbackEvent(
                        event_id=new_id("evt"),
                        tenant_id=ctx.tenant_id,
                        actor_id=actor_id,
                        event_type=FeedbackEventType.CHAT_PROMOTED_TO_GOLDEN,
                        target_kind=FeedbackTargetKind.GOLDEN_SQL,
                        target_id=promotion.golden_sql.golden_id,
                        payload={
                            "question": promotion.golden_sql.question,
                            "join_pins": promotion.extracted_join_pins,
                        },
                    ),
                )
        return mdl

    def _is_rls_predicate(self, conjunct_tokens: Sequence[SQLToken]) -> bool:
        has_rls_col = False
        has_eq = False
        has_param_or_const = False
        for i, tok in enumerate(conjunct_tokens):
            if tok.kind == "WORD" and tok.lower in self._rls_cols:
                if i == 0 or conjunct_tokens[i - 1].value == ".":
                    has_rls_col = True
            elif tok.value == "=":
                has_eq = True
            elif tok.kind in ("PARAM", "STRING", "NUMBER"):
                has_param_or_const = True
            elif tok.kind == "WORD" and "bound_tenant" in tok.lower:
                has_param_or_const = True
        return has_rls_col and has_eq and has_param_or_const

    @staticmethod
    def _parse_on_clause(
        on_tokens: Sequence[SQLToken],
        scope: _ParsedSelectScope,
        resolve_table: Any,
        extract_col_refs_fn: Any = None,
    ) -> tuple[list[tuple[str, str, str, str]], str | None]:
        pairs: list[tuple[str, str, str, str]] = []
        predicates: list[str] = []

        for conj in _split_top_level(on_tokens, "and"):
            while len(conj) >= 2 and conj[0].value == "(" and _find_matching_paren(conj, 0) == len(conj) - 1:
                conj = conj[1:-1]
            eq_idx = next((idx for idx, t in enumerate(conj) if t.value == "="), None)
            if eq_idx is None:
                continue
            lhs = conj[:eq_idx]
            rhs = conj[eq_idx + 1 :]
            if not lhs or not rhs:
                continue

            def _resolve_col_side(side: Sequence[SQLToken]) -> tuple[str, str] | None:
                if len(side) >= 3 and side[0].kind == "WORD" and side[1].value == ".":
                    dotted, end_i = _read_dotted_ident(side, 0)
                    if end_i == len(side):
                        parts = dotted.split(".")
                        col_nm = parts[-1]
                        tbl_key = ".".join(parts[:-1]).lower()
                        raw_t = scope.aliases.get(tbl_key, ".".join(parts[:-1]))
                        t_obj = resolve_table(raw_t)
                        if t_obj is not None:
                            return t_obj.fq_name, col_nm
                if extract_col_refs_fn is not None:
                    traced = extract_col_refs_fn(side, scope)
                    if len(traced) == 1 and "." in traced[0]:
                        t_part, c_part = traced[0].rsplit(".", 1)
                        return t_part, c_part
                return None

            l_col = _resolve_col_side(lhs)
            r_col = _resolve_col_side(rhs)
            if l_col and r_col:
                pairs.append((l_col[0], l_col[1], r_col[0], r_col[1]))
            elif l_col and len(rhs) == 1 and rhs[0].kind == "STRING":
                predicates.append(f"{l_col[1]} = {rhs[0].value}")
            elif r_col and len(lhs) == 1 and lhs[0].kind == "STRING":
                predicates.append(f"{r_col[1]} = {lhs[0].value}")

        return pairs, (" AND ".join(predicates) if predicates else None)

    @staticmethod
    def _match_edge_in_graph(
        graph: SteinerJoinGraph,
        pairs: Sequence[tuple[str, str, str, str]],
        predicate_clause: str | None,
    ) -> RelationshipEdge | None:
        sql_pair_set = {
            frozenset({(t1.lower(), c1.lower()), (t2.lower(), c2.lower())})
            for t1, c1, t2, c2 in pairs
        }
        pred_norm = (predicate_clause or "").strip().lower().replace(" ", "")

        best: RelationshipEdge | None = None
        for edge in graph.edges:
            edge_pair_set = {
                frozenset(
                    {
                        (edge.source_table.lower(), jp.src_col.lower()),
                        (edge.target_table.lower(), jp.dst_col.lower()),
                    }
                )
                for jp in edge.join_pairs
            }
            if edge_pair_set != sql_pair_set:
                continue
            edge_pred = (edge.predicate_clause or "").strip().lower().replace(" ", "")
            if edge_pred == pred_norm:
                return edge
            if not edge_pred and not pred_norm:
                best = edge
            elif edge_pred and pred_norm and (edge_pred in pred_norm or pred_norm in edge_pred):
                best = edge
        return best


__all__ = [
    "SQLToken",
    "tokenize_sql",
    "UnmatchedJoinCandidate",
    "ExtractedMDLPromotion",
    "ChatToMDLExtractor",
]
