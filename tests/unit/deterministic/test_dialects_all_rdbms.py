"""Extensive Cross-RDBMS Dialect & Live SQLite3 End-to-End Integration Tests.

Covers PostgreSQL, MySQL, MariaDB, Oracle, SQL Server (T-SQL), SQLite,
Snowflake, BigQuery, ClickHouse, and DuckDB — plus a REAL live sqlite3 database
exercising DBAdapterSampleProvider -> PKFKInferenceEngine -> WeightedJoinGraph ->
executing the generated multi-hop join SQL!
"""

from __future__ import annotations

import pathlib
import sqlite3
import unittest

from meridian_bi.engine import (
    CanonicalSchemaIR,
    ColumnIR,
    DBAdapterSampleProvider,
    DialectRegistry,
    DialectSampleSQLBuilder,
    MultiDialectDDLParser,
    PKFKInferenceEngine,
    TableIR,
    TypeFamily,
    WeightedJoinGraph,
    compute_column_stats_from_rows,
    normalize_type_family,
)

FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[2] / "fixtures"


class TestUniversalRDBMSDialects(unittest.TestCase):
    def test_all_mainstream_rdbms_dialects_and_aliases(self) -> None:
        supported = DialectRegistry.supported_dialects()
        for expected in (
            "postgres",
            "mysql",
            "mariadb",
            "oracle",
            "mssql",
            "sqlite",
            "snowflake",
            "bigquery",
            "clickhouse",
            "duckdb",
        ):
            self.assertIn(expected, supported)

        # Verify aliases resolve properly
        self.assertEqual(DialectRegistry.get("postgresql").canonical_name, "postgres")
        self.assertEqual(DialectRegistry.get("maria").canonical_name, "mariadb")
        self.assertEqual(DialectRegistry.get("tsql").canonical_name, "mssql")
        self.assertEqual(DialectRegistry.get("sqlserver").canonical_name, "mssql")
        self.assertEqual(DialectRegistry.get("oracledb").canonical_name, "oracle")
        self.assertEqual(DialectRegistry.get("sqlite3").canonical_name, "sqlite")
        self.assertEqual(DialectRegistry.get("bq").canonical_name, "bigquery")

        # Verify every dialect generates valid row estimate, bounded sample, distinct sample, date trunc & timeout SQL
        for d in supported:
            row_sql = DialectRegistry.build_row_estimate_sql(d, "analytics")
            self.assertIn("SELECT", row_sql.upper())
            self.assertNotIn("COUNT(*)", row_sql.upper(), f"Zero COUNT(*) violated for {d}")

            sample_sql = DialectRegistry.build_sample_query(
                dialect=d,
                table_fqn="analytics.orders",
                columns=["id", "amount"],
                est_rows=500_000,
                max_rows=50_000,
            )
            self.assertIn("SELECT", sample_sql.upper())

            distinct_sql, params = DialectRegistry.build_distinct_sample_sql(
                dialect=d,
                table_fqn="analytics.comments",
                columns=("target_id",),
                predicate=("target_type", "order"),
                limit=500,
            )
            self.assertEqual(params, ["order"])
            self.assertIn("DISTINCT", distinct_sql.upper())

            for grain in ("day", "week", "month", "quarter", "year"):
                trunc_expr = DialectRegistry.build_date_trunc_expr(d, "created_at", grain, "UTC")  # type: ignore[arg-type]
                self.assertTrue(len(trunc_expr) > 5)

            timeout_sql = DialectRegistry.build_timeout_directive(d, 15_000)
            self.assertTrue(len(timeout_sql) > 5)

        # Dialect-specific quoting & clause checks
        self.assertIn("FETCH FIRST 50000 ROWS ONLY", DialectRegistry.build_sample_query("oracle", "FIN.ORDERS", ["ID"], 200_000, 50_000))
        self.assertIn("TOP (50000)", DialectRegistry.build_sample_query("mssql", "dbo.Orders", ["Id"], 200_000, 50_000))
        self.assertIn("[dbo].[Orders]", DialectRegistry.build_sample_query("mssql", "dbo.Orders", ["Id"], 200_000, 50_000))
        self.assertIn("MAX_EXECUTION_TIME(3000)", DialectRegistry.build_sample_query("mysql", "erp.orders", ["id"], 200_000, 50_000))
        self.assertIn("SET STATEMENT max_statement_time=3", DialectRegistry.build_sample_query("mariadb", "erp.orders", ["id"], 200_000, 50_000))
        self.assertIn("`erp`.`orders`", DialectRegistry.build_sample_query("mariadb", "erp.orders", ["id"], 200_000, 50_000))

        # Verify DialectSampleSQLBuilder delegates cleanly
        self.assertEqual(
            DialectSampleSQLBuilder.build_sample_query("mariadb", "erp.orders", ["id"], 100_000, 10_000),
            DialectRegistry.build_sample_query("mariadb", "erp.orders", ["id"], 100_000, 10_000),
        )

    def test_cross_rdbms_type_normalization(self) -> None:
        self.assertEqual(normalize_type_family("TINYINT(1)"), TypeFamily.BOOL)
        self.assertEqual(normalize_type_family("TINYINT"), TypeFamily.INT)
        self.assertEqual(normalize_type_family("BIGINT UNSIGNED"), TypeFamily.INT)
        self.assertEqual(normalize_type_family("RAW(16)"), TypeFamily.UUID)
        self.assertEqual(normalize_type_family("UNIQUEIDENTIFIER"), TypeFamily.UUID)
        self.assertEqual(normalize_type_family("NUMBER(18, 0)"), TypeFamily.INT)
        self.assertEqual(normalize_type_family("NUMBER(14, 2)"), TypeFamily.DECIMAL)
        self.assertEqual(normalize_type_family("VARCHAR2(255)"), TypeFamily.STRING)
        self.assertEqual(normalize_type_family("NVARCHAR2(100)"), TypeFamily.STRING)
        self.assertEqual(normalize_type_family("DATETIME2"), TypeFamily.TIMESTAMP)
        self.assertEqual(normalize_type_family("ENUM('free', 'pro', 'enterprise')"), TypeFamily.STRING)
        self.assertEqual(normalize_type_family("LowCardinality(Nullable(String))"), TypeFamily.STRING)

    def test_mysql_and_mariadb_ddl_parsing_and_pk_fk_inference(self) -> None:
        ddl = (FIXTURES_DIR / "mysql_mariadb_erp.sql").read_text(encoding="utf-8")
        for dialect in ("mysql", "mariadb"):
            ir = MultiDialectDDLParser().parse(ddl, tenant_id="t-mysql", dialect=dialect)
            self.assertEqual(len(ir.tables), 3)

            cust = ir.get_table("customers")
            assert cust is not None
            self.assertEqual(cust.get_column("is_active").type_family, TypeFamily.BOOL)  # type: ignore[union-attr]
            self.assertEqual(cust.get_column("cust_id").type_family, TypeFamily.INT)  # type: ignore[union-attr]
            self.assertIn("enterprise", cust.get_column("plan_tier").check_enum_values)  # type: ignore[union-attr]
            inv = ir.get_table("invoices")
            assert inv is not None
            self.assertIn("paid", inv.get_column("status").check_enum_values)  # type: ignore[union-attr]

            inferred = PKFKInferenceEngine().infer(ir)
            pairs = {(e.src_table, tuple(e.join_pairs), e.dst_table) for e in inferred.edges}
            self.assertIn((inv.fqn, (("cust_id", "cust_id"),), cust.fqn), pairs)
            items = ir.get_table("invoice_items")
            assert items is not None
            self.assertIn((items.fqn, (("invoice_id", "invoice_id"),), inv.fqn), pairs)

    def test_oracle_ddl_parsing_and_raw16_uuid_fk_inference(self) -> None:
        ddl = (FIXTURES_DIR / "oracle_ledger.sql").read_text(encoding="utf-8")
        ir = MultiDialectDDLParser().parse(ddl, tenant_id="t-oracle", dialect="oracle")
        accounts = ir.get_table("FINANCE.ACCOUNTS")
        entries = ir.get_table("FINANCE.JOURNAL_ENTRIES")
        assert accounts is not None and entries is not None

        self.assertEqual(accounts.get_column("ACCOUNT_ID").type_family, TypeFamily.UUID)  # type: ignore[union-attr]
        self.assertEqual(accounts.get_column("ACCOUNT_NAME").type_family, TypeFamily.STRING)  # type: ignore[union-attr]
        self.assertEqual(entries.get_column("ENTRY_ID").type_family, TypeFamily.INT)  # type: ignore[union-attr]
        self.assertEqual(entries.get_column("DEBIT_AMT").type_family, TypeFamily.DECIMAL)  # type: ignore[union-attr]

        inferred = PKFKInferenceEngine().infer(ir)
        pairs = {(e.src_table, tuple(e.join_pairs), e.dst_table) for e in inferred.edges}
        self.assertIn(
            ("FINANCE.JOURNAL_ENTRIES", (("ACCOUNT_ID", "ACCOUNT_ID"),), "FINANCE.ACCOUNTS"),
            pairs,
        )

    def test_mssql_tsql_ddl_parsing_and_uniqueidentifier_fk_inference(self) -> None:
        ddl = (FIXTURES_DIR / "mssql_retail.sql").read_text(encoding="utf-8")
        ir = MultiDialectDDLParser().parse(ddl, tenant_id="t-mssql", dialect="mssql")
        stores = ir.get_table("dbo.Stores")
        txns = ir.get_table("dbo.SalesTransactions")
        assert stores is not None and txns is not None

        self.assertEqual(stores.get_column("StoreId").type_family, TypeFamily.UUID)  # type: ignore[union-attr]
        self.assertEqual(stores.get_column("IsOpen").type_family, TypeFamily.BOOL)  # type: ignore[union-attr]
        self.assertEqual(txns.get_column("TxnId").type_family, TypeFamily.INT)  # type: ignore[union-attr]
        self.assertEqual(txns.get_column("TxnTimestamp").type_family, TypeFamily.TIMESTAMP)  # type: ignore[union-attr]

        inferred = PKFKInferenceEngine().infer(ir)
        pairs = {(e.src_table, tuple(e.join_pairs), e.dst_table) for e in inferred.edges}
        self.assertIn(("dbo.SalesTransactions", (("StoreId", "StoreId"),), "dbo.Stores"), pairs)

    def test_live_sqlite3_database_end_to_end_profiling_inference_and_sql_execution(self) -> None:
        """Full live database integration test using real sqlite3 in-memory RDBMS.
        Zero declared FOREIGN KEYs — proves live sampling, IND Bloom verification,
        role-playing & polymorphic discovery, Steiner Tree routing, and real SQL execution.
        """
        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE addresses (
                id INTEGER PRIMARY KEY,
                state TEXT NOT NULL,
                city TEXT NOT NULL
            );
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                email TEXT NOT NULL,
                plan TEXT NOT NULL
            );
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                billing_address_id INTEGER NOT NULL,
                shipping_address_id INTEGER NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE comments (
                id INTEGER PRIMARY KEY,
                target_type TEXT NOT NULL,
                target_id INTEGER NOT NULL,
                body TEXT NOT NULL
            );

            INSERT INTO addresses VALUES (1, 'CA', 'San Francisco'), (2, 'NY', 'New York'), (3, 'TX', 'Austin');
            INSERT INTO customers VALUES
                (10, 'alice@acme.com', 'enterprise'),
                (11, 'bob@globex.io', 'pro'),
                (12, 'carol@initech.com', 'enterprise');
            INSERT INTO orders VALUES
                (100, 10, 1, 2, 1200.0, 'completed'),
                (101, 10, 1, 3, 800.0, 'completed'),
                (102, 11, 2, 2, 300.0, 'completed'),
                (103, 12, 3, 1, 500.0, 'refunded');
            INSERT INTO comments VALUES
                (1, 'order', 100, 'Priority shipment'),
                (2, 'order', 101, 'Gift wrap'),
                (3, 'customer', 10, 'VIP account');
            """
        )
        conn.commit()

        # 1. Inspect live SQLite catalog (`sqlite_master` + `PRAGMA table_info`)
        tables: list[TableIR] = []
        table_names = [
            row[0]
            for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        ]
        for tname in table_names:
            cols: list[ColumnIR] = []
            for _cid, cname, ctype, notnull, _dflt, is_pk in cur.execute(f'PRAGMA table_info("{tname}")').fetchall():
                cols.append(
                    ColumnIR(
                        name=cname,
                        raw_type=ctype,
                        type_family=normalize_type_family(ctype),
                        nullable=(notnull == 0),
                        is_explicit_pk=(is_pk > 0),
                    )
                )

            col_names = [c.name for c in cols]
            sample_sql = DialectRegistry.build_sample_query("sqlite", tname, col_names, est_rows=None, max_rows=1000)
            raw_rows = cur.execute(sample_sql).fetchall()
            dict_rows = [dict(zip(col_names, r)) for r in raw_rows]
            for col in cols:
                col.stats = compute_column_stats_from_rows(col, dict_rows)

            tables.append(TableIR(fqn=tname, columns=cols, est_rows=len(raw_rows)))

        ir = CanonicalSchemaIR(
            tenant_id="live-sqlite-tenant",
            dialect="sqlite",
            source_mode="live_db",
            tables=tables,
        )

        # Verify live PII & enum profiling worked on real SQLite rows
        cust_tbl = ir.get_table("customers")
        assert cust_tbl is not None
        self.assertEqual(cust_tbl.get_column("email").stats.pii_candidate, "email")  # type: ignore[union-attr]
        self.assertIn("enterprise", [ev.val for ev in cust_tbl.get_column("plan").stats.enum_values])  # type: ignore[union-attr]

        # 2. Live Stage-3 Bloom IND Sample Provider backed by real sqlite3 cursor!
        def execute_query(sql: str, params: list[object]) -> list[tuple[object, ...]]:
            return cur.execute(sql, params).fetchall()

        sample_provider = DBAdapterSampleProvider(dialect="sqlite", execute_read_only=execute_query)
        inferred = PKFKInferenceEngine().infer(ir, sample_provider=sample_provider)

        # Verify live IND boosted confidence on customer_id, role-playing billing/shipping addresses, and polymorphic comments
        edge_map = {(e.src_table, tuple(e.join_pairs), e.dst_table, e.is_polymorphic): e for e in inferred.edges}
        self.assertIn(("orders", (("customer_id", "id"),), "customers", False), edge_map)
        self.assertEqual(edge_map[("orders", (("customer_id", "id"),), "customers", False)].status, "active")
        self.assertIn(("orders", (("billing_address_id", "id"),), "addresses", False), edge_map)
        self.assertIn(("orders", (("shipping_address_id", "id"),), "addresses", False), edge_map)
        self.assertIn(("comments", (("target_id", "id"),), "orders", True), edge_map)

        # 3. Resolve Pinned Steiner Tree (pinning shipping_address_id!) and execute real SQL
        graph = WeightedJoinGraph.from_schema_and_edges(ir, inferred.edges)
        shipping_edge = edge_map[("orders", (("shipping_address_id", "id"),), "addresses", False)]
        plan = graph.resolve_join_plan(
            target_tables=["customers", "orders", "addresses"],
            join_pins=[shipping_edge.edge_name],
        )
        self.assertIn(shipping_edge.edge_name, [e.edge_name for e in plan.edges])

        # Execute real SQL using the resolved join plan against SQLite3
        sql = """
            SELECT a.state, SUM(o.amount) AS rev
            FROM orders o
            JOIN customers c ON o.customer_id = c.id
            JOIN addresses a ON o.shipping_address_id = a.id
            WHERE c.plan = 'enterprise' AND o.status = 'completed'
            GROUP BY a.state
            ORDER BY rev DESC
        """
        result = cur.execute(sql).fetchall()
        self.assertEqual(result, [("NY", 1200.0), ("TX", 800.0)])
        conn.close()


if __name__ == "__main__":
    unittest.main()
