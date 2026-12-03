"""Milestone 4 (M-H4) Deterministic Verification Suite: Self-Reinforcing Feedback Flywheel."""

from __future__ import annotations

import unittest

from meridian_bi.feedback_engine import FeedbackEngine, InMemoryFeedbackStore
from meridian_bi.join_graph import SteinerJoinGraph
from meridian_bi.models.registry import DeterministicHashEmbeddingProvider
from meridian_bi.relation_engine import RelationDiscoveryEngine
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
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantic_layer import (
    ComposableMDL,
    ComposableMDLCompiler,
    DeterministicAmbiguityGate,
    EntitySpec,
    FourChannelHybridRetriever,
)

TENANT_A = "11111111-1111-4111-8111-111111111111"
TENANT_B = "22222222-2222-4222-8222-222222222222"


def _build_ir_and_graph() -> tuple[CanonicalSchemaIR, SteinerJoinGraph, list[RelationshipEdge]]:
    ir = CanonicalSchemaIR(
        tenant_id=TENANT_A,
        connection_id="conn-1",
        schema_version=1,
        tables={
            "public.orders": TableIR(
                schema_name="public",
                table_name="orders",
                table_role="fact",
                row_count_est=5000,
                explicit_pks=[["order_id"]],
                columns={
                    "order_id": ColumnIR(name="order_id", raw_type="bigint", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "tenant_id": ColumnIR(name="tenant_id", raw_type="uuid", type_family=TypeFamily.UUID, nullable=False),
                    "billing_address_id": ColumnIR(name="billing_address_id", raw_type="bigint", type_family=TypeFamily.INT),
                    "shipping_address_id": ColumnIR(name="shipping_address_id", raw_type="bigint", type_family=TypeFamily.INT),
                    "amount": ColumnIR(name="amount", raw_type="numeric(12,2)", type_family=TypeFamily.DECIMAL),
                    "discount": ColumnIR(name="discount", raw_type="numeric(12,2)", type_family=TypeFamily.DECIMAL),
                    "status": ColumnIR(
                        name="status",
                        raw_type="varchar(32)",
                        type_family=TypeFamily.STRING,
                        stats=ColumnStats(
                            enum_values=[
                                EnumValueStat(value="completed", frequency_ratio=0.85),
                                EnumValueStat(value="cancelled", frequency_ratio=0.15),
                            ]
                        ),
                    ),
                },
            ),
            "public.addresses": TableIR(
                schema_name="public",
                table_name="addresses",
                table_role="dimension",
                row_count_est=1200,
                explicit_pks=[["address_id"]],
                columns={
                    "address_id": ColumnIR(name="address_id", raw_type="bigint", type_family=TypeFamily.INT, nullable=False, is_pk_declared=True),
                    "tenant_id": ColumnIR(name="tenant_id", raw_type="uuid", type_family=TypeFamily.UUID, nullable=False),
                    "state": ColumnIR(name="state", raw_type="varchar(16)", type_family=TypeFamily.STRING),
                },
            ),
        },
    )
    edges = [
        RelationshipEdge(
            edge_id="e_ship",
            edge_name="orders_to_shipping_address",
            source_table="public.orders",
            target_table="public.addresses",
            join_pairs=[JoinPair(src_col="shipping_address_id", dst_col="address_id")],
            cardinality="N:1",
            role_alias="shipping_address",
            source=EdgeSource.INFERRED,
            confidence=0.95,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.40,
        ),
        RelationshipEdge(
            edge_id="e_bill",
            edge_name="orders_to_billing_address",
            source_table="public.orders",
            target_table="public.addresses",
            join_pairs=[JoinPair(src_col="billing_address_id", dst_col="address_id")],
            cardinality="N:1",
            role_alias="billing_address",
            source=EdgeSource.INFERRED,
            confidence=0.92,
            governance_state=GovernanceState.ACTIVE,
            edge_weight=0.55,
        ),
    ]
    return ir, SteinerJoinGraph.from_schema_and_edges(ir, edges), edges


class TestM4FeedbackFlywheel(unittest.TestCase):
    def test_relation_approval_and_rejection_persist_across_resync(self) -> None:
        ctx_a = TenantContext(tenant_id=TENANT_A)
        ctx_b = TenantContext(tenant_id=TENANT_B)
        invalidations: list[str] = []
        engine = FeedbackEngine(
            InMemoryFeedbackStore(),
            on_graph_mutated=lambda c: invalidations.append(c.tenant_id),
        )
        ir, _, _ = _build_ir_and_graph()

        pending_edge = RelationshipEdge(
            edge_id="e_pend",
            edge_name="orders_to_shipping_address",
            source_table="public.orders",
            target_table="public.addresses",
            join_pairs=[JoinPair(src_col="shipping_address_id", dst_col="address_id")],
            cardinality="N:1",
            role_alias="shipping_address",
            source=EdgeSource.INFERRED,
            confidence=0.78,
            governance_state=GovernanceState.PENDING_REVIEW,
            edge_weight=1.25,
        )
        approved = engine.relations.approve_edge(ctx_a, pending_edge, actor_id="alice")
        self.assertEqual(approved.edge_weight, 0.10)
        self.assertEqual(approved.confidence, 1.0)
        self.assertEqual(approved.source, EdgeSource.MANUAL)
        self.assertEqual(approved.governance_state, GovernanceState.ACTIVE)
        self.assertEqual(invalidations, [TENANT_A])

        billing_edge = RelationshipEdge(
            edge_id="e_bill",
            edge_name="orders_to_billing_address",
            source_table="public.orders",
            target_table="public.addresses",
            join_pairs=[JoinPair(src_col="billing_address_id", dst_col="address_id")],
            cardinality="N:1",
            role_alias="billing_address",
            source=EdgeSource.INFERRED,
            confidence=0.80,
            governance_state=GovernanceState.PENDING_REVIEW,
            edge_weight=1.10,
        )
        rejected_edge, constraint = engine.relations.reject_edge(
            ctx_a, billing_edge, actor_id="alice", reason="false_positive"
        )
        self.assertEqual(rejected_edge.governance_state, GovernanceState.REJECTED)
        self.assertIn(constraint.canonical_signature, engine.relations.load_rejected_signatures(ctx_a))
        self.assertEqual(engine.relations.load_rejected_constraints(ctx_b), [])

        discovery = RelationDiscoveryEngine()
        res = discovery.discover(
            ir,
            rejected_constraints=engine.relations.load_rejected_constraints(ctx_a),
        )
        active_and_pending_sigs = {
            e.canonical_signature() for e in (*res.active_edges, *res.pending_edges)
        }
        self.assertNotIn(constraint.canonical_signature, active_and_pending_sigs)
        self.assertIn(
            constraint.canonical_signature,
            {e.canonical_signature() for e in res.suppressed_edges},
        )

    def test_chat_to_mdl_lineage_preserves_role_pin_strips_rls_and_indexes_golden(self) -> None:
        ctx = TenantContext(tenant_id=TENANT_A)
        engine = FeedbackEngine()
        ir, graph, _ = _build_ir_and_graph()

        verified_sql = """
        WITH scoped_orders AS (
            SELECT
                o.order_id,
                o.billing_address_id,
                o.amount - COALESCE(o.discount, 0) AS net_line
            FROM public.orders o
            WHERE o.status = 'completed' AND o.tenant_id = :bound_tenant_id
        )
        SELECT
            a.state,
            SUM(so.net_line) AS net_revenue
        FROM scoped_orders so
        JOIN public.addresses a ON so.billing_address_id = a.address_id
        WHERE a.tenant_id = :bound_tenant_id
        GROUP BY a.state
        """

        promo = engine.chat_extractor.extract(
            name="Net Revenue",
            metric_id="net_revenue",
            question="Show net revenue by billing state for completed orders",
            verified_sql=verified_sql,
            dialect="postgres",
            schema_ir=ir,
            graph=graph,
            base_entity="orders",
        )

        self.assertEqual(promo.extracted_join_pins, ["orders_to_billing_address"])
        self.assertIn("public.orders.amount", promo.metric.column_refs)
        self.assertIn("public.orders.discount", promo.metric.column_refs)
        self.assertIn("COALESCE", promo.metric.expression_sql.upper())
        self.assertIsNotNone(promo.segment)
        assert promo.segment is not None
        self.assertIn("completed", promo.segment.filter_sql)
        self.assertNotIn("tenant_id", promo.segment.filter_sql.lower())

        mdl = ComposableMDL(
            tenant_id=TENANT_A,
            entities={
                "orders": EntitySpec(
                    entity_id="orders",
                    display_name="Orders",
                    base_table="public.orders",
                    primary_key_cols=["order_id"],
                )
            },
        )
        engine.chat_extractor.promote_into_mdl(ctx, mdl, promo, store=engine.store)
        artifact = ComposableMDLCompiler().compile(ir, graph, mdl)
        self.assertEqual(artifact.drift_flagged_ids, [])
        self.assertEqual(artifact.metrics["net_revenue"].status, "active")
        self.assertEqual(len(artifact.golden_sql_cards), 1)

        retriever = FourChannelHybridRetriever()
        provider = DeterministicHashEmbeddingProvider(model_id="bge-m3", dimensions=1024)
        retriever.index_compiled_artifact(ctx, artifact, schema_ir=ir, provider=provider)
        sres = retriever.search(
            ctx,
            "Show net revenue by billing state for completed orders",
            provider=provider,
        )
        self.assertEqual(len(sres.golden_sql_hits), 1)
        self.assertEqual(sres.golden_sql_hits[0].join_pins, ["orders_to_billing_address"])

    def test_ambiguity_learner_promotes_default_and_bypasses_gate_on_4th_query(self) -> None:
        ctx = TenantContext(tenant_id=TENANT_A)
        engine = FeedbackEngine()
        ir, graph, _ = _build_ir_and_graph()

        amb_key = "role_join:public.orders->public.addresses"
        self.assertIsNone(
            engine.ambiguity.record_choice(
                ctx,
                ambiguity_type="unpinned_role_playing_join",
                ambiguity_key=amb_key,
                chosen_option_id="orders_to_shipping_address",
                chosen_join_pins=["orders_to_shipping_address"],
                num_options=2,
            )
        )
        self.assertIsNone(
            engine.ambiguity.record_choice(
                ctx,
                ambiguity_type="unpinned_role_playing_join",
                ambiguity_key=amb_key,
                chosen_option_id="orders_to_shipping_address",
                chosen_join_pins=["orders_to_shipping_address"],
                num_options=2,
            )
        )
        card = engine.ambiguity.record_choice(
            ctx,
            ambiguity_type="unpinned_role_playing_join",
            ambiguity_key=amb_key,
            chosen_option_id="orders_to_shipping_address",
            chosen_join_pins=["orders_to_shipping_address"],
            num_options=2,
        )
        self.assertIsNotNone(card)
        assert card is not None
        self.assertEqual(card.card_kind, "default_join_pin_suggestion")

        defaults = engine.ambiguity.accept_default_card(ctx, card.card_id)
        self.assertEqual(defaults[amb_key], "orders_to_shipping_address")

        mdl = ComposableMDL(tenant_id=TENANT_A)
        artifact = ComposableMDLCompiler().compile(ir, graph, mdl)
        retriever = FourChannelHybridRetriever()
        retriever.index_compiled_artifact(ctx, artifact, schema_ir=ir)
        sres = retriever.search(ctx, "Count orders by address")
        plan = graph.resolve_join_plan(["public.orders", "public.addresses"])
        decision = DeterministicAmbiguityGate().evaluate(
            "Count orders by address",
            sres,
            join_plan=plan,
            default_preferences=engine.ambiguity.get_default_preferences(ctx),
        )
        self.assertFalse(decision.needs_clarification)
        self.assertIn("orders_to_shipping_address", decision.resolved_join_pins)
        self.assertIn(amb_key, decision.applied_default_keys)

    def test_repair_empty_and_query_log_diagnostics_mining_and_isolation(self) -> None:
        ctx_a = TenantContext(tenant_id=TENANT_A)
        ctx_b = TenantContext(tenant_id=TENANT_B)
        engine = FeedbackEngine()

        c1 = engine.diagnostics.record_gatekeeper_failure(
            ctx_a, check_name="catalog", failure_category="unknown_column", identifier="orders.amt", sql="SELECT amt FROM orders"
        )
        c2 = engine.diagnostics.record_gatekeeper_failure(
            ctx_a, check_name="catalog", failure_category="unknown_column", identifier="orders.amt", sql="SELECT amt FROM orders"
        )
        c3 = engine.diagnostics.record_gatekeeper_failure(
            ctx_a, check_name="catalog", failure_category="unknown_column", identifier="orders.amt", sql="SELECT amt FROM orders"
        )
        self.assertIsNone(c1)
        self.assertIsNone(c2)
        self.assertIsNotNone(c3)
        assert c3 is not None
        self.assertEqual(c3.card_kind, "schema_drift_repair")

        self.assertIsNone(
            engine.diagnostics.record_empty_diagnostic(
                ctx_a,
                table_fqn="public.orders",
                column_name="status",
                missing_literal="complted",
                suggested_enum_value="completed",
            )
        )
        ecard = engine.diagnostics.record_empty_diagnostic(
            ctx_a,
            table_fqn="public.orders",
            column_name="status",
            missing_literal="complted",
            suggested_enum_value="completed",
        )
        self.assertIsNotNone(ecard)
        assert ecard is not None
        self.assertEqual(ecard.card_kind, "enum_value_drift")

        log_cards = engine.diagnostics.ingest_query_log_candidates(
            ctx_a,
            [
                {
                    "source_table": "public.orders",
                    "target_table": "public.addresses",
                    "join_pairs": [("billing_address_id", "address_id")],
                    "frequency": 14,
                    "distinct_users": 3,
                },
                {
                    "source_table": "public.orders",
                    "target_table": "public.addresses",
                    "join_pairs": [("shipping_address_id", "address_id")],
                    "frequency": 3,
                    "distinct_users": 1,
                },
            ],
        )
        self.assertEqual(len(log_cards), 1)
        self.assertEqual(log_cards[0].card_kind, "query_log_join_promotion")

        self.assertEqual(len(engine.store.list_improvement_cards(ctx_a, status="open")), 3)
        self.assertEqual(engine.store.list_improvement_cards(ctx_b, status="open"), [])


if __name__ == "__main__":
    unittest.main()
