"""Multi-Dialect DDL & Query-Log AST Parser.

Delegates automatically to `sqlglot` when installed in production; provides a
deterministic pure-Python recursive multi-dialect parser fallback so unit suites
and offline tooling execute identically in minimal environments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from .schema_ir import (
    CanonicalSchemaIR,
    ColumnIR,
    ExplicitConstraintIR,
    TableIR,
    TypeFamily,
)

try:
    import sqlglot
    from sqlglot import exp as sqlglot_exp

    HAS_SQLGLOT = True
except ImportError:  # pragma: no cover - fallback path verified in minimal runtime
    sqlglot = None
    sqlglot_exp = None
    HAS_SQLGLOT = False


def normalize_type_family(raw_type: str) -> TypeFamily:
    """Normalize SQL dialect types across Postgres, MySQL, MariaDB, Oracle,
    SQL Server (T-SQL), SQLite, Snowflake, BigQuery, ClickHouse, and DuckDB.
    """
    raw_upper = raw_type.strip().upper()
    # Iteratively unwrap nested ClickHouse LowCardinality(Nullable(...)) wrappers
    unwrapped = raw_upper
    while True:
        next_val = re.sub(r"^(?:LOWCARDINALITY|NULLABLE)\s*\((.*)\)$", r"\1", unwrapped).strip()
        if next_val == unwrapped:
            break
        unwrapped = next_val

    # MySQL / MariaDB boolean idiom: TINYINT(1)
    if re.fullmatch(r"TINYINT\s*\(\s*1\s*\)", unwrapped):
        return TypeFamily.BOOL

    # Oracle RAW(16) is commonly used for UUID/GUID storage
    if re.fullmatch(r"RAW\s*\(\s*16\s*\)", unwrapped):
        return TypeFamily.UUID

    # Oracle / Snowflake NUMBER(p, 0) or NUMBER(10) -> INT; NUMBER(p, s>0) -> DECIMAL
    if re.match(r"^NUMBER\s*\(\s*\d+\s*(?:,\s*0\s*)?\)$", unwrapped):
        return TypeFamily.INT

    t = re.sub(r"\(.*?\)", "", unwrapped).strip()
    t = (
        t.replace("UNSIGNED", "")
        .replace("WITH TIME ZONE", "")
        .replace("WITHOUT TIME ZONE", "")
        .replace("WITH LOCAL TIME ZONE", "")
        .strip()
    )

    if any(k in t for k in ("UUID", "UNIQUEIDENTIFIER", "GUID")):
        return TypeFamily.UUID
    if any(k in t for k in ("TIMESTAMP", "DATETIME", "TIMESTAMPTZ", "SMALLDATETIME", "DATETIME2", "DATETIMEOFFSET")):
        return TypeFamily.TIMESTAMP
    if t == "DATE":
        return TypeFamily.DATE
    if any(k in t for k in ("BOOL", "BIT")):
        return TypeFamily.BOOL
    if any(k in t for k in ("JSON", "VARIANT", "OBJECT", "SUPER", "STRUCT", "XML")):
        return TypeFamily.JSON
    if any(k in t for k in ("DECIMAL", "NUMERIC", "MONEY", "SMALLMONEY", "NUMBER", "BIGNUMERIC", "DEC")):
        return TypeFamily.DECIMAL
    if any(k in t for k in ("FLOAT", "DOUBLE", "REAL", "FLOAT64", "FLOAT32", "BINARY_FLOAT", "BINARY_DOUBLE")):
        return TypeFamily.FLOAT
    if any(
        k in t
        for k in (
            "INT",
            "INTEGER",
            "SERIAL",
            "BIGSERIAL",
            "SMALLSERIAL",
            "TINYINT",
            "SMALLINT",
            "MEDIUMINT",
            "BIGINT",
            "INT64",
            "INT32",
            "UINT",
        )
    ):
        return TypeFamily.INT
    if any(
        k in t
        for k in (
            "CHAR",
            "TEXT",
            "MEDIUMTEXT",
            "LONGTEXT",
            "STRING",
            "CLOB",
            "NCLOB",
            "NVARCHAR",
            "NVARCHAR2",
            "VARCHAR",
            "VARCHAR2",
            "ENUM",
            "SET",
            "CITEXT",
            "SYSNAME",
        )
    ):
        return TypeFamily.STRING
    if any(k in t for k in ("BYTEA", "BINARY", "VARBINARY", "BLOB", "LONGBLOB", "RAW", "BYTES", "IMAGE")):
        return TypeFamily.BINARY
    return TypeFamily.UNKNOWN


def _clean_ident(ident: str) -> str:
    parts = [p.strip().strip('"`[]') for p in ident.strip().split(".")]
    return ".".join(p for p in parts if p)


def _split_top_level_commas(body: str) -> list[str]:
    items: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    buf: list[str] = []

    for ch in body:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                piece = "".join(buf).strip()
                if piece:
                    items.append(piece)
                buf = []
                continue
        buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


class MultiDialectDDLParser:
    """Parses multi-statement DDL scripts into a CanonicalSchemaIR."""

    def parse(
        self,
        ddl_sql: str,
        tenant_id: str,
        dialect: str = "postgres",
        default_schema: Optional[str] = None,
    ) -> CanonicalSchemaIR:
        from .dialects import DialectRegistry

        resolved_schema = default_schema
        if resolved_schema is None:
            try:
                resolved_schema = DialectRegistry.get(dialect).default_schema or "public"
            except ValueError:
                resolved_schema = "public"

        if HAS_SQLGLOT:
            tables = self._parse_with_sqlglot(ddl_sql, dialect, resolved_schema)
        else:
            tables = self._parse_native(ddl_sql, resolved_schema)

        return CanonicalSchemaIR(
            tenant_id=tenant_id,
            dialect=dialect,
            source_mode="ddl_only",
            tables=tables,
        )

    def _qualify(self, raw_table: str, default_schema: str) -> str:
        cleaned = _clean_ident(raw_table)
        if "." not in cleaned and default_schema:
            return f"{default_schema}.{cleaned}"
        return cleaned

    def _parse_with_sqlglot(
        self, ddl_sql: str, dialect: str, default_schema: str
    ) -> list[TableIR]:  # pragma: no cover
        tables: list[TableIR] = []
        assert sqlglot is not None and sqlglot_exp is not None
        statements = sqlglot.parse(ddl_sql, read=dialect)

        for stmt in statements:
            if not isinstance(stmt, sqlglot_exp.Create):
                continue
            schema_expr = stmt.this
            if not isinstance(schema_expr, sqlglot_exp.Schema):
                continue
            tbl_expr = schema_expr.this
            if not isinstance(tbl_expr, sqlglot_exp.Table):
                continue

            parts = [p for p in [tbl_expr.catalog, tbl_expr.db, tbl_expr.name] if p]
            fqn = ".".join(parts) if len(parts) > 1 else self._qualify(tbl_expr.name, default_schema)
            columns: list[ColumnIR] = []
            constraints: list[ExplicitConstraintIR] = []

            for expr in schema_expr.expressions:
                if isinstance(expr, sqlglot_exp.ColumnDef):
                    col_name = expr.name
                    raw_type = expr.kind.sql(dialect=dialect) if expr.kind else "UNKNOWN"
                    nullable = True
                    is_pk = False
                    is_unique = False
                    is_identity = "SERIAL" in raw_type.upper()
                    check_vals: list[str] = []
                    comment = ""

                    for con in expr.constraints:
                        kind = con.kind
                        if isinstance(kind, sqlglot_exp.NotNullColumnConstraint):
                            nullable = False
                        elif isinstance(kind, sqlglot_exp.PrimaryKeyColumnConstraint):
                            is_pk = True
                            nullable = False
                        elif isinstance(kind, sqlglot_exp.UniqueColumnConstraint):
                            is_unique = True
                        elif isinstance(
                            kind,
                            (sqlglot_exp.AutoIncrementColumnConstraint, sqlglot_exp.GeneratedAsIdentityColumnConstraint),
                        ):
                            is_identity = True
                        elif isinstance(kind, sqlglot_exp.CommentColumnConstraint):
                            comment = str(kind.this.name if kind.this else "")
                        elif isinstance(kind, sqlglot_exp.CheckColumnConstraint):
                            check_vals.extend(self._extract_check_literals(kind.sql()))
                        elif isinstance(kind, sqlglot_exp.Reference):
                            ref_tbl = self._qualify(kind.this.this.sql(), default_schema)
                            ref_cols = [c.name for c in kind.this.expressions]
                            constraints.append(
                                ExplicitConstraintIR(
                                    kind="foreign_key",
                                    columns=[col_name],
                                    ref_table=ref_tbl,
                                    ref_columns=ref_cols,
                                )
                            )

                    columns.append(
                        ColumnIR(
                            name=col_name,
                            raw_type=raw_type,
                            type_family=normalize_type_family(raw_type),
                            nullable=nullable,
                            is_explicit_pk=is_pk,
                            is_unique=is_unique,
                            is_identity=is_identity,
                            comment=comment,
                            check_enum_values=check_vals,
                        )
                    )
                elif isinstance(expr, sqlglot_exp.PrimaryKey):
                    pk_cols = [c.name for c in expr.expressions]
                    constraints.append(ExplicitConstraintIR(kind="primary_key", columns=pk_cols))
                elif isinstance(expr, sqlglot_exp.UniqueColumnConstraint):
                    u_cols = [c.name for c in expr.this.expressions] if expr.this else []
                    if u_cols:
                        constraints.append(ExplicitConstraintIR(kind="unique", columns=u_cols))
                elif isinstance(expr, sqlglot_exp.ForeignKey):
                    src_cols = [c.name for c in expr.expressions]
                    ref = expr.args.get("reference")
                    if ref is not None:
                        ref_tbl = self._qualify(ref.this.this.sql(), default_schema)
                        ref_cols = [c.name for c in ref.this.expressions]
                        constraints.append(
                            ExplicitConstraintIR(
                                kind="foreign_key",
                                columns=src_cols,
                                ref_table=ref_tbl,
                                ref_columns=ref_cols,
                            )
                        )

            self._propagate_table_constraints(columns, constraints)
            tables.append(TableIR(fqn=fqn, columns=columns, constraints=constraints))

        return tables

    def _parse_native(self, ddl_sql: str, default_schema: str) -> list[TableIR]:
        # Strip SQL line and block comments cleanly
        cleaned = re.sub(r"/\*.*?\*/", " ", ddl_sql, flags=re.DOTALL)
        cleaned = re.sub(r"--[^\n]*", "", cleaned)

        tables: list[TableIR] = []
        create_pattern = re.compile(
            r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([^\s(]+)\s*\(",
            re.IGNORECASE,
        )

        pos = 0
        while True:
            match = create_pattern.search(cleaned, pos)
            if not match:
                break
            raw_table = match.group(1)
            fqn = self._qualify(raw_table, default_schema)

            # Find matching closing parenthesis
            start_body = match.end()
            depth = 1
            in_single = False
            i = start_body
            while i < len(cleaned) and depth > 0:
                ch = cleaned[i]
                if ch == "'":
                    in_single = not in_single
                elif not in_single:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                i += 1
            body = cleaned[start_body : i - 1]
            pos = i

            columns: list[ColumnIR] = []
            constraints: list[ExplicitConstraintIR] = []

            for clause in _split_top_level_commas(body):
                clause_stripped = clause.strip()
                if not clause_stripped:
                    continue

                # Optional CONSTRAINT <name> prefix
                con_name: Optional[str] = None
                con_prefix = re.match(
                    r"^CONSTRAINT\s+([`\"\[\]\w]+)\s+(.*)$",
                    clause_stripped,
                    re.IGNORECASE | re.DOTALL,
                )
                if con_prefix:
                    con_name = _clean_ident(con_prefix.group(1))
                    clause_body = con_prefix.group(2).strip()
                else:
                    clause_body = clause_stripped

                # Table-level PRIMARY KEY (...)
                pk_m = re.match(r"^PRIMARY\s+KEY\s*\(([^)]+)\)", clause_body, re.IGNORECASE)
                if pk_m:
                    pk_cols = [_clean_ident(c) for c in pk_m.group(1).split(",")]
                    constraints.append(ExplicitConstraintIR(kind="primary_key", columns=pk_cols, name=con_name))
                    continue

                # Table-level UNIQUE (...)
                uq_m = re.match(r"^UNIQUE\s*(?:KEY|INDEX)?\s*(?:[`\"\[\]\w]+\s*)?\(([^)]+)\)", clause_body, re.IGNORECASE)
                if uq_m:
                    u_cols = [_clean_ident(c) for c in uq_m.group(1).split(",")]
                    constraints.append(ExplicitConstraintIR(kind="unique", columns=u_cols, name=con_name))
                    continue

                # Table-level FOREIGN KEY (...) REFERENCES tbl(...)
                fk_m = re.match(
                    r"^FOREIGN\s+KEY\s*\(([^)]+)\)\s*REFERENCES\s+([^\s(]+)\s*\(([^)]+)\)",
                    clause_body,
                    re.IGNORECASE,
                )
                if fk_m:
                    src_cols = [_clean_ident(c) for c in fk_m.group(1).split(",")]
                    ref_tbl = self._qualify(fk_m.group(2), default_schema)
                    ref_cols = [_clean_ident(c) for c in fk_m.group(3).split(",")]
                    constraints.append(
                        ExplicitConstraintIR(
                            kind="foreign_key",
                            columns=src_cols,
                            ref_table=ref_tbl,
                            ref_columns=ref_cols,
                            name=con_name,
                        )
                    )
                    continue

                # Skip standalone CHECK / INDEX clauses
                if re.match(r"^(?:CHECK|INDEX|KEY)\b", clause_body, re.IGNORECASE):
                    continue

                # Column definition: <col_name> <type[(...)]> [UNSIGNED] [constraints...]
                col_m = re.match(
                    r"^([`\"\[\]\w]+)\s+([A-Za-z0-9_]+(?:\s*\([^()]*(?:\([^()]*\)[^()]*)*\))?(?:\s+UNSIGNED|\s+(?:WITH|WITHOUT)\s+(?:LOCAL\s+)?TIME\s+ZONE|\s+PRECISION|\s+VARYING)*)\s*(.*)$",
                    clause_body,
                    re.IGNORECASE | re.DOTALL,
                )
                if not col_m:
                    continue

                col_name = _clean_ident(col_m.group(1))
                raw_type = col_m.group(2).strip()
                rest = col_m.group(3).strip()

                is_pk = bool(re.search(r"\bPRIMARY\s+KEY\b", rest, re.IGNORECASE))
                nullable = not (is_pk or bool(re.search(r"\bNOT\s+NULL\b", rest, re.IGNORECASE)))
                is_unique = bool(re.search(r"\bUNIQUE\b", rest, re.IGNORECASE))
                is_identity = bool(
                    re.search(
                        r"\b(AUTO_INCREMENT|AUTOINCREMENT|IDENTITY(?:\s*\([^)]*\))?|GENERATED\s+.*AS\s+IDENTITY)\b",
                        rest,
                        re.IGNORECASE,
                    )
                    or "SERIAL" in raw_type.upper()
                )
                check_vals = self._extract_check_literals(rest)
                # Also extract MySQL/MariaDB ENUM('a','b','c') inline values
                if raw_type.upper().startswith("ENUM"):
                    check_vals.extend(re.findall(r"'([^']+)'", raw_type))
                comment_m = re.search(r"\bCOMMENT\s+'([^']*)'", rest, re.IGNORECASE)
                comment = comment_m.group(1) if comment_m else ""

                # Inline REFERENCES tbl(col)
                inline_ref = re.search(r"\bREFERENCES\s+([^\s(]+)\s*\(([^)]+)\)", rest, re.IGNORECASE)
                if inline_ref:
                    ref_tbl = self._qualify(inline_ref.group(1), default_schema)
                    ref_cols = [_clean_ident(c) for c in inline_ref.group(2).split(",")]
                    constraints.append(
                        ExplicitConstraintIR(
                            kind="foreign_key",
                            columns=[col_name],
                            ref_table=ref_tbl,
                            ref_columns=ref_cols,
                        )
                    )

                columns.append(
                    ColumnIR(
                        name=col_name,
                        raw_type=raw_type,
                        type_family=normalize_type_family(raw_type),
                        nullable=nullable,
                        is_explicit_pk=is_pk,
                        is_unique=is_unique,
                        is_identity=is_identity,
                        comment=comment,
                        check_enum_values=check_vals,
                    )
                )

            self._propagate_table_constraints(columns, constraints)
            tables.append(TableIR(fqn=fqn, columns=columns, constraints=constraints))

        return tables

    @staticmethod
    def _extract_check_literals(clause: str) -> list[str]:
        in_m = re.search(r"\bIN\s*\(([^)]+)\)", clause, re.IGNORECASE)
        if not in_m:
            return []
        return re.findall(r"'([^']+)'", in_m.group(1))

    @staticmethod
    def _propagate_table_constraints(
        columns: list[ColumnIR], constraints: list[ExplicitConstraintIR]
    ) -> None:
        col_map = {c.name.lower(): c for c in columns}
        for con in constraints:
            if con.kind == "primary_key" and len(con.columns) == 1:
                c = col_map.get(con.columns[0].lower())
                if c:
                    c.is_explicit_pk = True
                    c.nullable = False
            elif con.kind == "unique" and len(con.columns) == 1:
                c = col_map.get(con.columns[0].lower())
                if c:
                    c.is_unique = True


@dataclass
class MinedJoinObservation:
    src_table: str
    dst_table: str
    join_pairs: list[tuple[str, str]]
    predicate_clause: Optional[str] = None
    frequency: int = 1
    distinct_users: set[str] = field(default_factory=set)


@dataclass
class MinedMetricCandidate:
    expression: str
    base_tables: list[str]
    frequency: int = 1


class QueryLogJoinMiner:
    """Mines production JOIN ... ON clauses (including composite & polymorphic
    predicates) and frequent metric aggregations from historical SELECT queries.
    """

    def mine(
        self,
        queries: list[tuple[str, str]],  # list of (sql_text, user_id)
        schema_ir: CanonicalSchemaIR,
    ) -> tuple[list[MinedJoinObservation], list[MinedMetricCandidate]]:
        join_acc: dict[tuple[str, str, tuple[tuple[str, str], ...], str], MinedJoinObservation] = {}
        metric_acc: dict[str, MinedMetricCandidate] = {}

        for sql, user_id in queries:
            alias_map = self._extract_alias_map(sql, schema_ir)
            if not alias_map:
                continue

            # Extract JOIN ... ON ... blocks
            on_blocks = re.findall(
                r"\bJOIN\s+[^\s]+\s*(?:AS\s+)?(?:[\w]+)?\s+ON\s+(.*?)(?=\b(?:LEFT|RIGHT|INNER|OUTER|FULL|CROSS|JOIN|WHERE|GROUP|ORDER|LIMIT|HAVING|UNION)\b|;|$)",
                sql,
                flags=re.IGNORECASE | re.DOTALL,
            )

            for on_clause in on_blocks:
                eq_matches = re.findall(
                    r"([\w]+)\.([\w]+)\s*=\s*([\w]+)\.([\w]+)",
                    on_clause,
                )
                pred_matches = re.findall(
                    r"([\w]+)\.([\w]+)\s*=\s*'([^']+)'",
                    on_clause,
                )
                if not eq_matches:
                    continue

                # Group equalities by table pair
                pair_map: dict[tuple[str, str], list[tuple[str, str]]] = {}
                for a1, c1, a2, c2 in eq_matches:
                    t1 = alias_map.get(a1.lower())
                    t2 = alias_map.get(a2.lower())
                    if not t1 or not t2 or t1 == t2:
                        continue
                    # Canonicalize direction by ordering alphabetically unless already ordered
                    if t1 <= t2:
                        key_pair = (t1, t2)
                        col_pair = (c1.lower(), c2.lower())
                    else:
                        key_pair = (t2, t1)
                        col_pair = (c2.lower(), c1.lower())
                    pair_map.setdefault(key_pair, [])
                    if col_pair not in pair_map[key_pair]:
                        pair_map[key_pair].append(col_pair)

                for (t1, t2), col_pairs in pair_map.items():
                    sorted_pairs = tuple(sorted(col_pairs))
                    pred_str: Optional[str] = None
                    for pa, pc, pval in pred_matches:
                        pt = alias_map.get(pa.lower())
                        if pt in (t1, t2):
                            pred_str = f"{pt}.{pc.lower()} = '{pval}'"
                            break
                    acc_key = (t1, t2, sorted_pairs, pred_str or "")
                    if acc_key not in join_acc:
                        join_acc[acc_key] = MinedJoinObservation(
                            src_table=t1,
                            dst_table=t2,
                            join_pairs=list(sorted_pairs),
                            predicate_clause=pred_str,
                            frequency=1,
                            distinct_users={user_id},
                        )
                    else:
                        join_acc[acc_key].frequency += 1
                        join_acc[acc_key].distinct_users.add(user_id)

            # Mine frequent aggregate expressions for Layer 2 Metric suggestions
            agg_matches = re.findall(
                r"\b((?:SUM|AVG|COUNT|MIN|MAX)\s*\([^()]*(?:\([^()]*\)[^()]*)*\))",
                sql,
                flags=re.IGNORECASE,
            )
            tables_used = sorted(set(alias_map.values()))
            for agg in agg_matches:
                norm_agg = re.sub(r"\s+", " ", agg.strip())
                if norm_agg not in metric_acc:
                    metric_acc[norm_agg] = MinedMetricCandidate(
                        expression=norm_agg, base_tables=tables_used, frequency=1
                    )
                else:
                    metric_acc[norm_agg].frequency += 1

        mined_joins = sorted(join_acc.values(), key=lambda o: (-o.frequency, o.src_table, o.dst_table))
        mined_metrics = sorted(metric_acc.values(), key=lambda m: (-m.frequency, m.expression))
        return mined_joins, mined_metrics

    @staticmethod
    def _extract_alias_map(sql: str, schema_ir: CanonicalSchemaIR) -> dict[str, str]:
        alias_map: dict[str, str] = {}
        matches = re.findall(
            r"\b(?:FROM|JOIN)\s+([`\"\[\]\w.]+)(?:\s+(?:AS\s+)?([A-Za-z_][\w]*))?",
            sql,
            flags=re.IGNORECASE,
        )
        reserved = {"on", "where", "inner", "left", "right", "full", "outer", "join", "group", "order", "limit", "having"}
        for raw_tbl, raw_alias in matches:
            tbl_obj = schema_ir.get_table(_clean_ident(raw_tbl))
            if not tbl_obj:
                continue
            alias_map[tbl_obj.short_name.lower()] = tbl_obj.fqn
            alias_map[tbl_obj.fqn.lower()] = tbl_obj.fqn
            if raw_alias and raw_alias.lower() not in reserved:
                alias_map[raw_alias.lower()] = tbl_obj.fqn
        return alias_map
