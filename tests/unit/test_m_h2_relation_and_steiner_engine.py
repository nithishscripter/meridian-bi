"""Milestone 2 (M-H2) Deterministic Verification Suite:
  - 2-column & 3-column composite ERP PK/FK discovery (NDV-ordered PKs + abbreviated/exact FKs)
  - Role-playing dimensions (billing/shipping/created_by/updated_by + self-ref manager)
  - Polymorphic associations (<stem>_type + <stem>_id) with STI namespaces & predicated IND
  - O(1) Min/Max range containment & Anti-Triviality guard (max <= 50 & lexical < 0.30)
  - Permanent RejectedRelationConstraint suppression across re-sync (composite order-independent + polymorphic sibling safety)
  - Pinned Weighted Steiner Tree (single pin, simultaneous multi-role pins, unpinned role ambiguity detection)
  - Direct & transitive Multi-Fact Chasm Trap, 1:N fan-out, M:N bridge fan-out, and zero snowflake false positives
  - 500-table stress test & tenant-prefixed serialization round-trip
"""

from __future__ import annotations

import unittest
from typing import Any

from meridian_bi.feedback_engine import RejectedRelationConstraint
from meridian_bi.join_graph import SteinerJoinGraph
from meridian_bi.relation_engine import (
    BloomFilter,
    RelationDiscoveryEngine,
)
from meridian_bi.schema_ir import (
    CanonicalSchemaIR,
    ColumnIR,
    ColumnStats,
    EdgeSource,
    EnumValueStat,
    GovernanceState,
    JoinPair,
    RelationshipEdge,
    TableIR,
    TypeFamily,
)


class InMemorySampleProvider:
    """Deterministic in-memory LiveSampleProvider for Stage 1 & Stage 3 verification."""

    def __init__(self, rows_by_table: dict[str, list[dict[str, Any]]]) -> None:
        self.rows_by_table = rows_by_table

    def get_column_sample(
        self,
        table_fqn: str,
        columns: tuple[str, ...],
        predicate: tuple[str, str] | None = None,
        limit: int = 1000,
    ) -> list[Any]:
        rows = self.rows_by_table.get(table_fqn, [])
        if predicate is not None:
            pcol, pval = predicate
            rows = [r for r in rows if r.get(pcol) == pval]
        out: list[Any] = []
        for r in rows[:limit]:
            if len(columns) == 1:
                v = r.get(columns[0])
                if v is not None:
                    out.append(v)
            else:
                tup = tuple(r.get(c) for c in columns)
                if all(v is not None for v in tup):
                    out.append(tup)
        return out

    def get_pk_bloom_or_set(
        self, table_fqn: str, pk_columns: tuple[str, ...]
    ) -> BloomFilter | None:
        samples = self.get_column_sample(table_fqn, pk_columns, limit=100_000)
        if not samples:
            return None
        bf = BloomFilter(max(len(samples), 64))
        for s in samples:
            bf.add(s)
        return bf


def _col(
    name: str,
    raw_type: str,
    fam: TypeFamily,
    *,
    nullable: bool = True,
    pk: bool = False,
    ndv: int | None = None,
    min_val: Any = None,
    max_val: Any = None,
    enums: list[str] | None = None,
) -> ColumnIR:
    return ColumnIR(
        name=name,
        raw_type=raw_type,
        type_family=fam,
        nullable=nullable,
        is_pk_declared=pk,
        stats=ColumnStats(
            ndv=ndv,
            null_ratio=0.0 if not nullable else 0.05,
            min_val=min_val,
            max_val=max_val,
            enum_values=[EnumValueStat(value=v) for v in (enums or [])],
        ),
    )


class TestM2HardenedRelationEngine(unittest.TestCase):
    def test_2_and_3_column_composite_erp_keys_live_and_ddl(self) -> None:
        # 2-col composite PK on erp.orders (no explicit PK; discovered via NDV-ordered live sample)
        # 3-col composite PK on erp.ledger_headers (explicit PK)
        orders_rows = [
            {"company_code": "US01", "order_num": 1000 + i, "region_code": "NA"}
            for i in range(40)
        ] + [
            {"company_code": "EU01", "order_num": 1000 + i, "region_code": "EMEA"}
            for i in range(40)
        ]
        items_rows = [
            {"comp_code": "US01", "ord_num": 1000 + (i % 40), "line_no": i + 1}
            for i in range(80)
        ]
        ledger_rows = [
            {"company_code": "US01", "fiscal_year": 2026, "doc_num": 500 + i}
            for i in range(30)
        ]
        posting_rows = [
            {"company_code": "US01", "fiscal_year": 2026, "doc_num": 500 + (i % 30), "seq": i}
            for i in range(60)
        ]

        ir = CanonicalSchemaIR(
            tenant_id="tenant-erp",
            connection_id="conn-erp",
            ingestion_mode="live_db",
            tables={
                "erp.orders": TableIR(
                    schema_name="erp",
                    table_name="orders",
                    row_count_est=80,
                    columns={
                        # Intentionally put low-NDV column first to verify descending NDV product ordering
                        "region_code": _col("region_code", "varchar(8)", TypeFamily.STRING, nullable=False, ndv=2),
                        "company_code": _col("company_code", "varchar(8)", TypeFamily.STRING, nullable=False, ndv=2),
                        "order_num": _col("order_num", "integer", TypeFamily.INT, nullable=False, ndv=40, min_val=1000, max_val=1039),
                    },
                ),
                "erp.order_items": TableIR(
                    schema_name="erp",
                    table_name="order_items",
                    row_count_est=80,
                    columns={
                        "comp_code": _col("comp_code", "varchar(8)", TypeFamily.STRING, nullable=False, ndv=1),
                        "ord_num": _col("ord_num", "integer", TypeFamily.INT, nullable=False, ndv=40, min_val=1000, max_val=1039),
                        "line_no": _col("line_no", "integer", TypeFamily.INT, nullable=False, ndv=80),
                    },
                ),
                "erp.ledger_headers": TableIR(
                    schema_name="erp",
                    table_name="ledger_headers",
                    row_count_est=30,
                    explicit_pks=[["company_code", "fiscal_year", "doc_num"]],
                    columns={
                        "company_code": _col("company_code", "varchar(8)", TypeFamily.STRING, nullable=False, pk=True),
                        "fiscal_year": _col("fiscal_year", "integer", TypeFamily.INT, nullable=False, pk=True, min_val=2025, max_val=2026),
                        "doc_num": _col("doc_num", "integer", TypeFamily.INT, nullable=False, pk=True, min_val=500, max_val=529),
                    },
                ),
                "erp.ledger_postings": TableIR(
                    schema_name="erp",
                    table_name="ledger_postings",
                    row_count_est=60,
                    columns={
                        "company_code": _col("company_code", "varchar(8)", TypeFamily.STRING, nullable=False),
                        "fiscal_year": _col("fiscal_year", "integer", TypeFamily.INT, nullable=False, min_val=2026, max_val=2026),
                        "doc_num": _col("doc_num", "integer", TypeFamily.INT, nullable=False, min_val=500, max_val=529),
                        "seq": _col("seq", "integer", TypeFamily.INT, nullable=False),
                    },
                ),
            },
        )
        provider = InMemorySampleProvider(
            {
                "erp.orders": orders_rows,
                "erp.order_items": items_rows,
                "erp.ledger_headers": ledger_rows,
                "erp.ledger_postings": posting_rows,
            }
        )

        res = RelationDiscoveryEngine().discover(ir, sample_provider=provider)

        # Stage 1: NDV-ordered composite PK discovered on erp.orders (company_code + order_num or region_code + order_num;
        # both have NDV=80, tie-breaker picks ("company_code", "order_num")!)
        self.assertEqual(set(res.inferred_pks["erp.orders"]), {"company_code", "order_num"})

        # Stage 2D: 2-col abbreviated composite FK (comp_code, ord_num) -> (company_code, order_num)
        comp_2 = [
            e
            for e in res.edges
            if e.source_table == "erp.order_items" and e.target_table == "erp.orders"
        ]
        self.assertEqual(len(comp_2), 1)
        self.assertTrue(comp_2[0].is_composite)
        self.assertEqual(
            set(comp_2[0].join_pairs_as_tuples()),
            {("comp_code", "company_code"), ("ord_num", "order_num")},
        )

        # Stage 2D: 3-col composite FK
        comp_3 = [
            e
            for e in res.edges
            if e.source_table == "erp.ledger_postings" and e.target_table == "erp.ledger_headers"
        ]
        self.assertEqual(len(comp_3), 1)
        self.assertEqual(len(comp_3[0].join_pairs), 3)
        self.assertEqual(comp_3[0].governance_state, GovernanceState.ACTIVE)

        # Swapped-order composite RejectedRelationConstraint permanently suppresses edge on re-sync
        swapped_edge = RelationshipEdge(
            edge_id="swapped",
            edge_name="swapped_comp",
            source_table="erp.order_items",
            target_table="erp.orders",
            join_pairs=[("ord_num", "order_num"), ("comp_code", "company_code")],
        )
        comp_rejection = RejectedRelationConstraint(
            constraint_id="rc-comp-1",
            tenant_id="tenant-erp",
            canonical_signature=swapped_edge.canonical_signature(),
            source_table="erp.order_items",
            target_table="erp.orders",
            join_pairs=[("ord_num", "order_num"), ("comp_code", "company_code")],
            rejected_by="analyst",
        )
        res_resync = RelationDiscoveryEngine().discover(
            ir,
            sample_provider=provider,
            rejected_constraints=[comp_rejection],
        )
        self.assertFalse(
            any(
                e.source_table == "erp.order_items" and e.target_table == "erp.orders"
                for e in res_resync.edges
            )
        )
        self.assertTrue(
            any(
                e.canonical_signature() == swapped_edge.canonical_signature()
                for e in res_resync.suppressed_edges
            )
        )

    def test_role_playing_polymorphic_anti_triviality_and_rejection_persistence(self) -> None:
        ir = CanonicalSchemaIR(
            tenant_id="tenant-ecom",
            connection_id="conn-ecom",
            ingestion_mode="live_db",
            tables={
                "public.addresses": TableIR(
                    schema_name="public",
                    table_name="addresses",
                    table_role="dimension",
                    row_count_est=100,
                    explicit_pks=[["id"]],
                    columns={
                        "id": _col("id", "bigint", TypeFamily.INT, nullable=False, pk=True, ndv=100, min_val=1, max_val=100),
                        "state": _col("state", "varchar(10)", TypeFamily.STRING),
                    },
                ),
                "public.users": TableIR(
                    schema_name="public",
                    table_name="users",
                    table_role="dimension",
                    row_count_est=50,
                    explicit_pks=[["id"]],
                    columns={
                        "id": _col("id", "bigint", TypeFamily.INT, nullable=False, pk=True, ndv=50, min_val=1, max_val=50),
                        "manager_id": _col("manager_id", "bigint", TypeFamily.INT, min_val=1, max_val=50),
                    },
                ),
                "public.countries": TableIR(
                    schema_name="public",
                    table_name="countries",
                    table_role="dimension",
                    row_count_est=200,
                    explicit_pks=[["id"]],
                    columns={
                        "id": _col("id", "bigint", TypeFamily.INT, nullable=False, pk=True, ndv=200, min_val=1, max_val=200),
                    },
                ),
                "public.orders": TableIR(
                    schema_name="public",
                    table_name="orders",
                    table_role="fact",
                    row_count_est=200,
                    explicit_pks=[["id"]],
                    columns={
                        "id": _col("id", "bigint", TypeFamily.INT, nullable=False, pk=True, ndv=200, min_val=1001, max_val=1200),
                        "billing_address_id": _col("billing_address_id", "bigint", TypeFamily.INT, nullable=False, min_val=1, max_val=100),
                        "shipping_address_id": _col("shipping_address_id", "bigint", TypeFamily.INT, nullable=False, min_val=1, max_val=100),
                        "created_by_user_id": _col("created_by_user_id", "bigint", TypeFamily.INT, nullable=False, min_val=1, max_val=50),
                        "updated_by": _col("updated_by", "bigint", TypeFamily.INT, nullable=False, min_val=1, max_val=50),
                        # Anti-triviality trap: small int 1..10 that overlaps countries.id
                        "quantity_key": _col("quantity_key", "bigint", TypeFamily.INT, min_val=1, max_val=10),
                        # O(1) Min/Max range violation trap: max=999999 > addresses.id max=100
                        "delivery_address_id": _col("delivery_address_id", "bigint", TypeFamily.INT, min_val=1, max_val=999999),
                    },
                ),
                "public.invoices": TableIR(
                    schema_name="public",
                    table_name="invoices",
                    table_role="fact",
                    row_count_est=100,
                    explicit_pks=[["id"]],
                    columns={
                        "id": _col("id", "bigint", TypeFamily.INT, nullable=False, pk=True, ndv=100, min_val=2001, max_val=2100),
                    },
                ),
                "public.audit_logs": TableIR(
                    schema_name="public",
                    table_name="audit_logs",
                    row_count_est=120,
                    explicit_pks=[["id"]],
                    columns={
                        "id": _col("id", "bigint", TypeFamily.INT, nullable=False, pk=True),
                        "entity_type": _col(
                            "entity_type",
                            "varchar(64)",
                            TypeFamily.STRING,
                            enums=["Order", "App\\Models\\Invoice"],
                        ),
                        "entity_id": _col("entity_id", "bigint", TypeFamily.INT),
                    },
                ),
            },
        )

        provider = InMemorySampleProvider(
            {
                "public.addresses": [{"id": i} for i in range(1, 101)],
                "public.users": [{"id": i, "manager_id": max(1, i - 1)} for i in range(1, 51)],
                "public.countries": [{"id": i} for i in range(1, 201)],
                "public.orders": [
                    {
                        "id": 1001 + i,
                        "billing_address_id": (i % 100) + 1,
                        "shipping_address_id": ((i + 17) % 100) + 1,
                        "created_by_user_id": (i % 50) + 1,
                        "updated_by": ((i + 5) % 50) + 1,
                        "quantity_key": (i % 10) + 1,
                        "delivery_address_id": 999999,
                    }
                    for i in range(200)
                ],
                "public.invoices": [{"id": 2001 + i} for i in range(100)],
                "public.audit_logs": (
                    [{"id": i, "entity_type": "Order", "entity_id": 1001 + i} for i in range(60)]
                    + [
                        {
                            "id": 100 + i,
                            "entity_type": "App\\Models\\Invoice",
                            "entity_id": 2001 + i,
                        }
                        for i in range(60)
                    ]
                ),
            }
        )

        engine = RelationDiscoveryEngine()
        res = engine.discover(ir, sample_provider=provider)

        # 1. Role-playing edges: billing_address, shipping_address, created_by_user, updated_by_user, manager_user
        aliases = {e.role_alias for e in res.active_edges if e.role_alias}
        self.assertTrue(
            {
                "billing_address",
                "shipping_address",
                "created_by_user",
                "updated_by_user",
                "manager_user",
            }.issubset(aliases),
            f"Missing expected role aliases; got {aliases}",
        )

        # 2. Anti-triviality blocked quantity_key -> countries.id
        self.assertFalse(
            any(
                e.source_table == "public.orders"
                and e.target_table == "public.countries"
                and e.join_pairs[0].src_col == "quantity_key"
                for e in res.edges
            )
        )

        # 3. O(1) Min/Max range containment blocked delivery_address_id -> addresses.id
        self.assertFalse(
            any(
                e.source_table == "public.orders"
                and e.join_pairs[0].src_col == "delivery_address_id"
                for e in res.edges
            )
        )

        # 4. Polymorphic edges (including STI namespace App\Models\Invoice -> public.invoices)
        poly_edges = [e for e in res.active_edges if e.source == EdgeSource.POLYMORPHIC]
        poly_targets = {e.target_table for e in poly_edges}
        self.assertEqual(poly_targets, {"public.orders", "public.invoices"})

        # 5. Permanent Rejection Suppression across re-sync:
        # Reject ONLY audit_logs -> orders polymorphic edge and updated_by -> users edge
        poly_order_edge = next(e for e in poly_edges if e.target_table == "public.orders")
        updated_by_edge = next(e for e in res.active_edges if e.role_alias == "updated_by_user")

        rejections = [
            RejectedRelationConstraint(
                constraint_id="rc-poly-1",
                tenant_id="tenant-ecom",
                canonical_signature=poly_order_edge.canonical_signature(),
                source_table=poly_order_edge.source_table,
                target_table=poly_order_edge.target_table,
                join_pairs=poly_order_edge.join_pairs_as_tuples(),
                predicate_clause=poly_order_edge.predicate_clause,
                rejected_by="analyst",
            ),
            RejectedRelationConstraint(
                constraint_id="rc-role-1",
                tenant_id="tenant-ecom",
                canonical_signature=updated_by_edge.canonical_signature(),
                source_table=updated_by_edge.source_table,
                target_table=updated_by_edge.target_table,
                join_pairs=updated_by_edge.join_pairs_as_tuples(),
                rejected_by="analyst",
            ),
        ]

        res_resync = engine.discover(
            ir,
            sample_provider=provider,
            rejected_constraints=rejections,
        )
        resync_sigs = {e.canonical_signature() for e in res_resync.edges}
        suppressed_sigs = {e.canonical_signature() for e in res_resync.suppressed_edges}
        self.assertNotIn(poly_order_edge.canonical_signature(), resync_sigs)
        self.assertNotIn(updated_by_edge.canonical_signature(), resync_sigs)
        self.assertIn(poly_order_edge.canonical_signature(), suppressed_sigs)
        self.assertIn(updated_by_edge.canonical_signature(), suppressed_sigs)

        # Sibling polymorphic edge (audit_logs -> invoices) MUST remain ACTIVE!
        remaining_poly = [e for e in res_resync.active_edges if e.source == EdgeSource.POLYMORPHIC]
        self.assertEqual([e.target_table for e in remaining_poly], ["public.invoices"])


class TestM2HardenedSteinerJoinGraph(unittest.TestCase):
    def _build_commerce_graph(self) -> SteinerJoinGraph:
        tables = {
            "public.customers": {"fqn": "public.customers", "short_name": "customers", "role_hint": "dimension"},
            "public.addresses": {"fqn": "public.addresses", "short_name": "addresses", "role_hint": "dimension"},
            "public.orders": {"fqn": "public.orders", "short_name": "orders", "role_hint": "fact"},
            "public.order_items": {"fqn": "public.order_items", "short_name": "order_items", "role_hint": "fact"},
            "public.support_tickets": {"fqn": "public.support_tickets", "short_name": "support_tickets", "role_hint": "fact"},
            "public.products": {"fqn": "public.products", "short_name": "products", "role_hint": "dimension"},
            "public.tags": {"fqn": "public.tags", "short_name": "tags", "role_hint": "dimension"},
            "public.product_tags": {"fqn": "public.product_tags", "short_name": "product_tags", "role_hint": "bridge"},
        }
        edges = [
            RelationshipEdge(
                edge_id="e1",
                edge_name="orders_to_customers",
                source_table="public.orders",
                target_table="public.customers",
                join_pairs=[JoinPair(src_col="customer_id", dst_col="id")],
                cardinality="N:1",
                source=EdgeSource.EXPLICIT,
                confidence=1.0,
                governance_state=GovernanceState.ACTIVE,
                edge_weight=0.10,
            ),
            RelationshipEdge(
                edge_id="e2",
                edge_name="order_items_to_orders",
                source_table="public.order_items",
                target_table="public.orders",
                join_pairs=[JoinPair(src_col="order_id", dst_col="id")],
                cardinality="N:1",
                source=EdgeSource.EXPLICIT,
                confidence=1.0,
                governance_state=GovernanceState.ACTIVE,
                edge_weight=0.10,
            ),
            RelationshipEdge(
                edge_id="e3",
                edge_name="tickets_to_customers",
                source_table="public.support_tickets",
                target_table="public.customers",
                join_pairs=[JoinPair(src_col="customer_id", dst_col="id")],
                cardinality="N:1",
                source=EdgeSource.EXPLICIT,
                confidence=1.0,
                governance_state=GovernanceState.ACTIVE,
                edge_weight=0.10,
            ),
            RelationshipEdge(
                edge_id="e4",
                edge_name="orders_to_billing_address",
                source_table="public.orders",
                target_table="public.addresses",
                join_pairs=[JoinPair(src_col="billing_address_id", dst_col="id")],
                cardinality="N:1",
                role_alias="billing_address",
                source=EdgeSource.INFERRED,
                confidence=0.92,
                governance_state=GovernanceState.ACTIVE,
                edge_weight=0.50,
            ),
            RelationshipEdge(
                edge_id="e5",
                edge_name="orders_to_shipping_address",
                source_table="public.orders",
                target_table="public.addresses",
                join_pairs=[JoinPair(src_col="shipping_address_id", dst_col="id")],
                cardinality="N:1",
                role_alias="shipping_address",
                source=EdgeSource.INFERRED,
                confidence=0.92,
                governance_state=GovernanceState.ACTIVE,
                edge_weight=0.50,
            ),
            RelationshipEdge(
                edge_id="e6",
                edge_name="product_tags_to_products",
                source_table="public.product_tags",
                target_table="public.products",
                join_pairs=[JoinPair(src_col="product_id", dst_col="id")],
                cardinality="N:1",
                source=EdgeSource.INFERRED,
                confidence=0.95,
                governance_state=GovernanceState.ACTIVE,
                edge_weight=1.10,
            ),
            RelationshipEdge(
                edge_id="e7",
                edge_name="product_tags_to_tags",
                source_table="public.product_tags",
                target_table="public.tags",
                join_pairs=[JoinPair(src_col="tag_id", dst_col="id")],
                cardinality="N:1",
                source=EdgeSource.INFERRED,
                confidence=0.95,
                governance_state=GovernanceState.ACTIVE,
                edge_weight=1.10,
            ),
        ]
        return SteinerJoinGraph(tenant_id="tenant-c", compiled_version=3, tables=tables, edges=edges)

    def test_role_playing_single_pin_multi_pin_and_unpinned_ambiguity(self) -> None:
        g = self._build_commerce_graph()

        # 1. Unpinned traversal across (orders, addresses) surfaces role ambiguity!
        unpinned = g.resolve_join_plan(["public.orders", "public.addresses"])
        self.assertEqual(len(unpinned.unpinned_role_ambiguities), 1)
        self.assertEqual(
            set(unpinned.unpinned_role_ambiguities[0].candidate_role_aliases),
            {"billing_address", "shipping_address"},
        )

        # 2. Single semantic pin locks shipping_address at 0.01 and clears ambiguity
        ship_plan = g.resolve_join_plan(
            ["public.orders", "public.addresses"],
            join_pins=["shipping_address"],
        )
        self.assertEqual([e.role_alias for e in ship_plan.edges], ["shipping_address"])
        self.assertEqual(ship_plan.total_weight, 0.01)
        self.assertEqual(ship_plan.unpinned_role_ambiguities, [])

        # 3. Simultaneous multi-role pin retains BOTH billing_address AND shipping_address
        both_plan = g.resolve_join_plan(
            ["public.orders", "public.addresses"],
            join_pins=["orders_to_billing_address", "orders_to_shipping_address"],
        )
        self.assertEqual(
            {e.role_alias for e in both_plan.edges},
            {"billing_address", "shipping_address"},
        )
        rendered = both_plan.render_m_schema_join_block()
        self.assertIn("AS billing_address", rendered)
        self.assertIn("AS shipping_address", rendered)

    def test_chasm_traps_fanout_guards_and_zero_snowflake_false_positives(self) -> None:
        g = self._build_commerce_graph()

        # 1. Direct multi-fact chasm trap (orders + support_tickets -> customers)
        direct_chasm = g.resolve_join_plan(
            ["public.orders", "public.support_tickets"],
            aggregated_tables=["public.orders", "public.support_tickets"],
            serving_mode="mdl_sqlglot",
        )
        self.assertIn("public.customers", direct_chasm.injected_bridges)
        self.assertTrue(any(w.kind == "chasm_trap" for w in direct_chasm.fanout_warnings))
        rendered = direct_chasm.render_m_schema_join_block()
        self.assertIn("[FAN-OUT GUARD]", rendered)
        self.assertIn("separate CTEs", rendered)

        # 2. Cube adapter mode emits symmetric-aggregates directive
        cube_chasm = g.resolve_join_plan(
            ["public.orders", "public.support_tickets"],
            aggregated_tables=["public.orders", "public.support_tickets"],
            serving_mode="cube_adapter",
        )
        self.assertIn("Cube Core", cube_chasm.render_m_schema_join_block())

        # 3. Transitive multi-fact chasm trap (order_items -> orders -> customers + support_tickets -> customers)
        trans_chasm = g.resolve_join_plan(
            ["public.order_items", "public.support_tickets"],
            aggregated_tables=["public.order_items", "public.support_tickets"],
        )
        self.assertTrue(
            any(
                w.kind == "chasm_trap" and w.shared_dimension == "public.customers"
                for w in trans_chasm.fanout_warnings
            )
        )

        # 4. Linear snowflake chain (order_items -> orders -> customers) has ZERO chasm warnings
        snowflake = g.resolve_join_plan(
            ["public.order_items", "public.customers"],
            aggregated_tables=["public.order_items"],
        )
        self.assertEqual(snowflake.fanout_warnings, [])

        # 5. Direct 1:N fan-out (aggregating orders joined to order_items)
        fanout_1n = g.resolve_join_plan(
            ["public.orders", "public.order_items"],
            aggregated_tables=["public.orders"],
        )
        self.assertTrue(any(w.kind == "one_to_many_fanout" for w in fanout_1n.fanout_warnings))

        # 6. M:N bridge auto-injection & bridge fan-out warning
        mn_plan = g.resolve_join_plan(
            ["public.products", "public.tags"],
            aggregated_tables=["public.products"],
        )
        self.assertIn("public.product_tags", mn_plan.injected_bridges)
        self.assertTrue(any(w.kind == "bridge_mn_fanout" for w in mn_plan.fanout_warnings))

    def test_500_table_stress_latency_and_tenant_serialization(self) -> None:
        tables: dict[str, dict[str, Any]] = {}
        edges: list[RelationshipEdge] = []
        for i in range(500):
            fqn = f"public.tbl_{i}"
            tables[fqn] = {
                "fqn": fqn,
                "short_name": f"tbl_{i}",
                "role_hint": "dimension" if i % 5 == 0 else "fact",
            }
            if i > 0:
                parent_idx = (i - 1) // 2  # Binary tree over 500 tables
                edges.append(
                    RelationshipEdge(
                        edge_id=f"e_{i}",
                        edge_name=f"tbl_{i}_to_tbl_{parent_idx}",
                        source_table=fqn,
                        target_table=f"public.tbl_{parent_idx}",
                        join_pairs=[JoinPair(src_col=f"tbl_{parent_idx}_id", dst_col="id")],
                        cardinality="N:1",
                        source=EdgeSource.EXPLICIT,
                        confidence=1.0,
                        governance_state=GovernanceState.ACTIVE,
                        edge_weight=0.10,
                    )
                )

        g = SteinerJoinGraph(tenant_id="tenant-500", compiled_version=7, tables=tables, edges=edges)
        self.assertEqual(g.cache_key(), "t:tenant-500:graph:v7")

        # Round-trip byte serialization
        restored = SteinerJoinGraph.from_bytes(g.to_bytes())
        self.assertEqual(restored.cache_key(), "t:tenant-500:graph:v7")
        self.assertEqual(len(restored.edges), 499)

        plan = restored.resolve_join_plan(["public.tbl_450", "public.tbl_499", "public.tbl_12"])
        self.assertEqual(plan.disconnected_tables, [])
        self.assertLess(plan.solver_time_ms, 50.0)
        self.assertGreaterEqual(len(plan.edges), 5)


if __name__ == "__main__":
    unittest.main()
