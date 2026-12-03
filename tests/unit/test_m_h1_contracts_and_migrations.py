"""Milestone 1 (M-H1) Deterministic Verification Suite:
  - Canonical Pydantic v2 Schema IR, RelationshipEdge, ComposableMDL & Feedback models
  - Structural ban on detached string glossaries
  - Order-independent composite & polymorphic canonical_signature() invariants
  - Legacy JoinEdge / Layer2SemanticSpec backward-compatibility bridges
  - Static SQL RLS & constraint audit on migrations/002_hardening_and_feedback.sql
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from meridian_bi._pydantic_compat import ValidationError
from meridian_bi.engine.schema_ir import JoinEdge
from meridian_bi.feedback_engine import (
    AmbiguityPreferenceStat,
    FeedbackEvent,
    FeedbackEventType,
    FeedbackTargetKind,
    ImprovementCard,
    QueryExecutionAuditRecord,
    RejectedRelationConstraint,
)
from meridian_bi.schema_ir import (
    CanonicalSchemaIR,
    ColumnIR,
    ColumnStats,
    DriftReport,
    EdgeSource,
    EnumValueStat,
    ExplicitConstraintIR,
    GovernanceState,
    JoinPair,
    RelationshipEdge,
    TableIR,
    TypeFamily,
    compute_table_fingerprint,
)
from meridian_bi.semantic_layer import (
    ComposableMDL,
    DimensionSpec,
    EntitySpec,
    FiscalCalendarModel,
    GoldenSQLSpec,
    MetricSpec,
    PIIPolicyModel,
    SegmentSpec,
)
from meridian_bi.semantics.composable_mdl import (
    DimensionSpec as LegacyDimensionSpec,
    EntitySpec as LegacyEntitySpec,
    Layer2SemanticSpec,
    MetricSpec as LegacyMetricSpec,
    SegmentSpec as LegacySegmentSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestComposableMDLContracts(unittest.TestCase):
    def test_forbids_detached_glossary(self) -> None:
        with self.assertRaises(ValidationError):
            ComposableMDL(
                tenant_id="tenant-1",
                glossary={"revenue": "total sales"},  # type: ignore[call-arg]
            )

        with self.assertRaises(TypeError):
            Layer2SemanticSpec(
                tenant_id="tenant-1",
                glossary={"revenue": "total sales"},  # type: ignore[call-arg]
            )

    def test_metric_requires_column_refs_or_composed_from(self) -> None:
        with self.assertRaises(ValidationError):
            MetricSpec(
                metric_id="orphan_metric",
                display_name="Orphan Metric",
                entity_id="orders",
                expression_sql="SUM(total)",
            )

        base_metric = MetricSpec(
            metric_id="gross_revenue",
            display_name="Gross Revenue",
            entity_id="orders",
            expression_sql="SUM(public.orders.total_amount)",
            column_refs=["public.orders.total_amount"],
            aggregation_kind="sum",
        )
        self.assertEqual(base_metric.column_refs, ["public.orders.total_amount"])

        composed_metric = MetricSpec(
            metric_id="net_margin",
            display_name="Net Margin",
            entity_id="orders",
            expression_sql="{net_revenue} / NULLIF({gross_revenue}, 0)",
            composed_from=["net_revenue", "gross_revenue"],
            aggregation_kind="ratio",
        )
        self.assertEqual(composed_metric.composed_from, ["net_revenue", "gross_revenue"])

    def test_segment_dimension_and_golden_sql_require_typed_bindings(self) -> None:
        with self.assertRaises(ValidationError):
            SegmentSpec(
                segment_id="bad_seg",
                display_name="Bad Segment",
                entity_id="orders",
                filter_sql="status = 'paid'",
                column_refs=[],
            )

        with self.assertRaises(ValidationError):
            DimensionSpec(
                dimension_id="bad_dim",
                display_name="Bad Dim",
                entity_id="orders",
                expression_sql="state",
                column_refs=[],
            )

        with self.assertRaises(ValidationError):
            GoldenSQLSpec(
                golden_id="bad_golden",
                question="Total revenue?",
                sql="SELECT SUM(total) FROM public.orders",
                tables_used=[],
                column_refs=["public.orders.total"],
            )

        with self.assertRaises(ValidationError):
            GoldenSQLSpec(
                golden_id="bad_golden_cols",
                question="Total revenue?",
                sql="SELECT SUM(total) FROM public.orders",
                tables_used=["public.orders"],
                column_refs=[],
            )

    def test_fiscal_calendar_and_serving_mode_validation(self) -> None:
        cal = FiscalCalendarModel(
            fiscal_year_start_month=2,
            week_start_day="SUNDAY",
            timezone="America/New_York",
        )
        self.assertEqual(cal.timezone, "America/New_York")

        with self.assertRaises(ValidationError):
            FiscalCalendarModel(timezone="Mars/Olympus_Mons")

        with self.assertRaises(ValidationError):
            FiscalCalendarModel(fiscal_year_start_month=13)

        with self.assertRaises(ValidationError):
            ComposableMDL(tenant_id="tenant-1", serving_mode="direct_sql")  # type: ignore[arg-type]

        mdl_cube = ComposableMDL(tenant_id="tenant-1", serving_mode="cube_adapter")
        self.assertEqual(mdl_cube.serving_mode, "cube_adapter")

    def test_to_binding_refs_covers_all_five_object_kinds(self) -> None:
        mdl = ComposableMDL(
            tenant_id="tenant-1",
            fiscal_calendar=FiscalCalendarModel(fiscal_year_start_month=4, timezone="UTC"),
            pii_policies=[
                PIIPolicyModel(
                    column_ref="public.customers.email",
                    classification="email",
                    action="mask",
                )
            ],
            entities={
                "orders": EntitySpec(
                    entity_id="orders",
                    display_name="Orders",
                    base_table="public.orders",
                    primary_key_cols=["tenant_code", "order_id"],
                    default_time_column="created_at",
                )
            },
            segments={
                "completed_orders": SegmentSpec(
                    segment_id="completed_orders",
                    display_name="Completed Orders",
                    entity_id="orders",
                    filter_sql="public.orders.status = 'completed'",
                    column_refs=["public.orders.status"],
                )
            },
            dimensions={
                "shipping_state": DimensionSpec(
                    dimension_id="shipping_state",
                    display_name="Shipping State",
                    entity_id="orders",
                    expression_sql="public.addresses.state",
                    column_refs=["public.addresses.state"],
                    join_pins=["orders__shipping_address"],
                )
            },
            metrics={
                "net_revenue": MetricSpec(
                    metric_id="net_revenue",
                    display_name="Net Revenue",
                    entity_id="orders",
                    expression_sql="SUM(public.orders.net_amount)",
                    column_refs=["public.orders.net_amount"],
                    base_segments=["completed_orders"],
                    join_pins=["orders__shipping_address"],
                    default_time_column="public.orders.created_at",
                    aggregation_kind="sum",
                )
            },
            golden_sqls={
                "q1": GoldenSQLSpec(
                    golden_id="q1",
                    question="Net revenue by shipping state",
                    sql="SELECT a.state, SUM(o.net_amount) FROM public.orders o JOIN public.addresses a ON o.shipping_address_id = a.id GROUP BY 1",
                    tables_used=["public.orders", "public.addresses"],
                    column_refs=["public.orders.net_amount", "public.addresses.state"],
                    join_pins=["orders__shipping_address"],
                )
            },
        )

        refs = mdl.to_binding_refs()
        by_kind = {r.object_kind: r for r in refs}
        self.assertEqual(
            set(by_kind.keys()),
            {"entity", "segment", "dimension", "metric", "golden_sql"},
        )
        self.assertEqual(
            by_kind["entity"].column_refs,
            [
                "public.orders.tenant_code",
                "public.orders.order_id",
                "public.orders.created_at",
            ],
        )
        self.assertEqual(by_kind["dimension"].join_pins, ["orders__shipping_address"])
        self.assertEqual(by_kind["golden_sql"].join_pins, ["orders__shipping_address"])
        self.assertIn("public.orders.created_at", by_kind["metric"].column_refs)


class TestSchemaIRAndRelationshipEdge(unittest.TestCase):
    def test_composite_canonical_signature_is_order_independent(self) -> None:
        e1 = RelationshipEdge(
            edge_id="e-comp-1",
            edge_name="erp_line_items__erp_orders",
            source_table="erp.order_items",
            target_table="erp.orders",
            join_pairs=[
                JoinPair(src_col="company_code", dst_col="company_code"),
                JoinPair(src_col="order_num", dst_col="order_num"),
                JoinPair(src_col="fiscal_year", dst_col="fiscal_year"),
            ],
            source=EdgeSource.EXPLICIT,
            confidence=0.98,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.10,
        )
        e2 = RelationshipEdge(
            edge_id="e-comp-2",
            edge_name="erp_line_items__erp_orders_alt",
            source_table="ERP.ORDER_ITEMS",
            target_table="ERP.ORDERS",
            join_pairs=[
                ("fiscal_year", "fiscal_year"),
                ("order_num", "order_num"),
                ("company_code", "company_code"),
            ],
            source=EdgeSource.INFERRED,
            confidence=0.91,
            governance_state=GovernanceState.PENDING_REVIEW,
            edge_weight=0.50,
        )
        self.assertTrue(e1.is_composite)
        self.assertTrue(e2.is_composite)
        self.assertFalse(e1.is_polymorphic)
        self.assertEqual(e1.canonical_signature(), e2.canonical_signature())
        self.assertIn("erp.order_items.company_code = erp.orders.company_code", e1.to_sql_on_clause())
        self.assertIn("erp.order_items.fiscal_year = erp.orders.fiscal_year", e1.to_sql_on_clause())

    def test_polymorphic_edges_have_distinct_signatures(self) -> None:
        poly_order = RelationshipEdge(
            edge_id="e-poly-order",
            edge_name="audit_logs__orders",
            source_table="public.audit_logs",
            target_table="public.orders",
            join_pairs=[("entity_id", "id")],
            predicate_clause="entity_type = 'Order'",
            source=EdgeSource.POLYMORPHIC,
            confidence=0.92,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.25,
        )
        poly_invoice = RelationshipEdge(
            edge_id="e-poly-invoice",
            edge_name="audit_logs__invoices",
            source_table="public.audit_logs",
            target_table="public.invoices",
            join_pairs=[("entity_id", "id")],
            predicate_clause="entity_type = 'Invoice'",
            source=EdgeSource.POLYMORPHIC,
            confidence=0.92,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.25,
        )
        poly_order_alt_pred = RelationshipEdge(
            edge_id="e-poly-order-v2",
            edge_name="audit_logs__orders_v2",
            source_table="public.audit_logs",
            target_table="public.orders",
            join_pairs=[("entity_id", "id")],
            predicate_clause="entity_type = 'RefundOrder'",
            source=EdgeSource.POLYMORPHIC,
            confidence=0.88,
            governance_state=GovernanceState.PENDING_REVIEW,
            edge_weight=0.50,
        )
        self.assertTrue(poly_order.is_polymorphic)
        self.assertNotEqual(poly_order.canonical_signature(), poly_invoice.canonical_signature())
        self.assertNotEqual(poly_order.canonical_signature(), poly_order_alt_pred.canonical_signature())
        self.assertEqual(
            poly_order.to_sql_on_clause("al", "o"),
            "al.entity_id = o.id AND al.entity_type = 'Order'",
        )

    def test_relationship_edge_validation_guards(self) -> None:
        with self.assertRaises(ValidationError):
            RelationshipEdge(
                edge_id="e-empty",
                edge_name="bad",
                source_table="public.a",
                target_table="public.b",
                join_pairs=[],
            )

        with self.assertRaises(ValidationError):
            RelationshipEdge(
                edge_id="e-too-many",
                edge_name="bad",
                source_table="public.a",
                target_table="public.b",
                join_pairs=[("c1", "c1"), ("c2", "c2"), ("c3", "c3"), ("c4", "c4")],
            )

        with self.assertRaises(ValidationError):
            RelationshipEdge(
                edge_id="e-zero-weight",
                edge_name="bad",
                source_table="public.a",
                target_table="public.b",
                join_pairs=[("id", "id")],
                edge_weight=0.0,
            )

        with self.assertRaises(ValidationError):
            RelationshipEdge(
                edge_id="e-bad-conf",
                edge_name="bad",
                source_table="public.a",
                target_table="public.b",
                join_pairs=[("id", "id")],
                confidence=1.25,
            )

        pair = JoinPair(src_col="a", dst_col="b")
        with self.assertRaises(ValidationError):
            pair.src_col = "c"  # type: ignore[misc]

    def test_table_fingerprint_and_canonical_ir(self) -> None:
        t1 = TableIR(
            schema_name="public",
            table_name="orders",
            columns={
                "order_id": ColumnIR(
                    name="order_id",
                    raw_type="bigint",
                    type_family=TypeFamily.INT,
                    nullable=False,
                    is_pk_declared=True,
                    stats=ColumnStats(
                        row_count_est=1000,
                        ndv=1000,
                        null_ratio=0.0,
                        enum_values=[EnumValueStat(value="1", frequency_ratio=0.001)],
                    ),
                ),
                "status": ColumnIR(
                    name="status",
                    raw_type="varchar(32)",
                    type_family=TypeFamily.STRING,
                ),
            },
            explicit_pks=[["order_id"]],
            explicit_fks=[
                ExplicitConstraintIR(
                    name="fk_orders_cust",
                    constraint_type="FOREIGN_KEY",
                    columns=["order_id"],
                    ref_table="public.customers",
                    ref_columns=["id"],
                )
            ],
        )
        t2 = TableIR(
            schema_name="public",
            table_name="orders",
            columns={
                "status": t1.columns["status"],
                "order_id": t1.columns["order_id"],
            },
            explicit_pks=[["order_id"]],
            explicit_fks=t1.explicit_fks,
        )
        self.assertEqual(compute_table_fingerprint(t1), compute_table_fingerprint(t2))
        fp_before = t1.compute_fingerprint()
        t1.columns["amount"] = ColumnIR(
            name="amount", raw_type="numeric(12,2)", type_family=TypeFamily.DECIMAL
        )
        self.assertNotEqual(fp_before, compute_table_fingerprint(t1))

        ir = CanonicalSchemaIR(
            tenant_id="tenant-1",
            connection_id="conn-1",
            tables={t1.fq_name: t1},
        )
        self.assertIn("public.orders.order_id", ir.all_column_refs())
        self.assertFalse(DriftReport().has_drift)

    def test_legacy_bridges_preserve_contracts(self) -> None:
        legacy_edge = JoinEdge(
            edge_id="e-role-1",
            edge_name="orders__shipping_address",
            src_table="public.orders",
            dst_table="public.addresses",
            join_pairs=[("shipping_address_id", "id")],
            cardinality="N:1",
            source="inferred",
            confidence=0.91,
            status="active",
            edge_weight=0.22,
            role_alias="shipping_address",
            signals={"lexical": 0.85, "containment": 0.99},
        )
        canonical = legacy_edge.to_relationship_edge()
        self.assertEqual(legacy_edge.canonical_signature(), canonical.canonical_signature())
        round_tripped = JoinEdge.from_relationship_edge(canonical)
        self.assertEqual(round_tripped.canonical_signature(), canonical.canonical_signature())
        self.assertEqual(round_tripped.role_alias, "shipping_address")
        self.assertEqual(round_tripped.status, "active")

        legacy_l2 = Layer2SemanticSpec(
            tenant_id="tenant-1",
            entities={
                "orders": LegacyEntitySpec("orders", "Orders", "public.orders", ("id",)),
            },
            segments={
                "paid": LegacySegmentSpec(
                    "paid", "Paid", "public.orders", "public.orders.status = 'paid'", ("public.orders.status",)
                )
            },
            dimensions={
                "ship_state": LegacyDimensionSpec(
                    "ship_state", "Shipping State", "orders", "public.addresses.state", join_pins=("orders__shipping_address",)
                )
            },
            metrics={
                "rev": LegacyMetricSpec(
                    "rev", "Revenue", "orders", "SUM(public.orders.total)", column_refs=("public.orders.total",)
                )
            },
        )
        mdl = legacy_l2.to_composable_mdl()
        self.assertEqual(mdl.tenant_id, "tenant-1")
        self.assertIn("orders", mdl.entities)
        self.assertIn("paid", mdl.segments)
        self.assertIn("ship_state", mdl.dimensions)
        self.assertIn("rev", mdl.metrics)
        self.assertTrue(any(r.object_kind == "entity" for r in legacy_l2.to_binding_refs()))


class TestFeedbackEngineContracts(unittest.TestCase):
    def test_feedback_models_validate_and_round_trip(self) -> None:
        ev = FeedbackEvent(
            event_id="ev-1",
            tenant_id="tenant-1",
            actor_id="user-42",
            event_type=FeedbackEventType.RELATION_APPROVED,
            target_kind=FeedbackTargetKind.RELATIONSHIP_EDGE,
            target_id="edge-1",
            payload={"old_weight": 0.65, "new_weight": 0.10},
        )
        rehydrated = FeedbackEvent.model_validate(json.loads(ev.model_dump_json()))
        self.assertEqual(rehydrated.event_type, FeedbackEventType.RELATION_APPROVED)
        self.assertEqual(rehydrated.payload["new_weight"], 0.10)

        rej = RejectedRelationConstraint(
            constraint_id="rc-1",
            tenant_id="tenant-1",
            canonical_signature="public.orders->public.users|updated_by=id|",
            source_table="public.orders",
            target_table="public.users",
            join_pairs=[("updated_by", "id")],
            reason="False positive audit column",
            rejected_by="analyst-1",
        )
        self.assertEqual(rej.join_pairs, [("updated_by", "id")])

        pref = AmbiguityPreferenceStat(
            tenant_id="tenant-1",
            ambiguity_key="role_join:public.orders->public.addresses",
            chosen_option_id="orders__shipping_address",
            selection_count=3,
        )
        self.assertEqual(pref.selection_count, 3)

        audit = QueryExecutionAuditRecord(
            audit_id="aud-1",
            tenant_id="tenant-1",
            session_id="sess-1",
            question="Revenue by state",
            generated_sql="SELECT 1",
            execution_status="empty_result",
            row_count=0,
            repair_attempts=1,
            failure_category="enum_mismatch",
        )
        self.assertEqual(audit.execution_status, "empty_result")

        card = ImprovementCard(
            card_id="card-1",
            tenant_id="tenant-1",
            card_kind="default_join_pin_suggestion",
            title="Pin shipping_address as default",
            description="Selected 3/3 times",
            suggested_action={"edge_name": "orders__shipping_address"},
            occurrence_count=3,
        )
        self.assertEqual(card.status, "open")

        with self.assertRaises(ValidationError):
            AmbiguityPreferenceStat(
                tenant_id="tenant-1",
                ambiguity_key="k",
                chosen_option_id="opt",
                selection_count=0,
            )


class TestMigration002RLSAndSchemaAlignment(unittest.TestCase):
    def setUp(self) -> None:
        self.mig002 = (REPO_ROOT / "migrations" / "002_hardening_and_feedback.sql").read_text(
            encoding="utf-8"
        )

    def test_all_new_tables_enforce_strict_rls_with_check(self) -> None:
        expected_tables = [
            "feedback_events",
            "rejected_relation_constraints",
            "ambiguity_preference_stats",
            "query_execution_audit",
            "improvement_cards",
        ]
        for tbl in expected_tables:
            with self.subTest(table=tbl):
                self.assertRegex(
                    self.mig002,
                    rf"CREATE TABLE IF NOT EXISTS {tbl}\b",
                    f"Missing table {tbl}",
                )
                self.assertRegex(
                    self.mig002,
                    rf"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;",
                    f"Missing ENABLE RLS on {tbl}",
                )
                self.assertRegex(
                    self.mig002,
                    rf"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY;",
                    f"Missing FORCE RLS on {tbl}",
                )
                self.assertRegex(
                    self.mig002,
                    rf"CREATE POLICY tenant_isolation_{tbl} ON {tbl}\s+"
                    rf"USING \(tenant_id = current_setting\('app\.current_tenant_id', true\)::uuid\)\s+"
                    rf"WITH CHECK \(tenant_id = current_setting\('app\.current_tenant_id', true\)::uuid\);",
                    f"Missing USING + WITH CHECK policy on {tbl}",
                )

    def test_serving_mode_glossary_and_edge_constraints_aligned(self) -> None:
        self.assertIn("SET serving_mode = 'mdl_sqlglot'", self.mig002)
        self.assertIn("CHECK (serving_mode IN ('mdl_sqlglot', 'cube_adapter'))", self.mig002)
        self.assertIn("active_reranker_profile_id", self.mig002)

        self.assertIn("DELETE FROM semantic_objects WHERE object_type = 'glossary';", self.mig002)
        self.assertIn(
            "CHECK (object_type IN ('entity', 'segment', 'dimension', 'metric', 'golden_sql'))",
            self.mig002,
        )

        for src in EdgeSource:
            self.assertIn(f"'{src.value}'", self.mig002)
        for st in GovernanceState:
            self.assertIn(f"'{st.value}'", self.mig002)
        self.assertIn("CHECK (edge_weight > 0.0)", self.mig002)
        self.assertIn("idx_rel_edges_tenant_sig", self.mig002)


if __name__ == "__main__":
    unittest.main()
