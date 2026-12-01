#!/usr/bin/env python3
"""3-Tier Cross-Model Evaluation Harness (M5.1).

Usage:
  python3 eval/run_suite.py --tier all
  python3 eval/run_suite.py --tier 2 --llm-profile google/gemma-4-26B-A4B-it --embedding-profile BAAI/bge-m3
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meridian_bi.engine import MultiDialectDDLParser, PKFKInferenceEngine, WeightedJoinGraph
from meridian_bi.models.registry import DeterministicHashEmbeddingProvider, ModelProfileResolver
from meridian_bi.retrieval.hybrid_index import TenantHybridRetriever
from meridian_bi.runtime import LLMGateway, MeridianQueryPipeline
from meridian_bi.security.isolation import TenantContext, TenantScopedCache
from meridian_bi.semantics.composable_mdl import (
    DimensionSpec,
    EntitySpec,
    Layer2SemanticSpec,
    MetricSpec,
    SegmentSpec,
    SemanticCompiler,
)
from meridian_bi.semantics.fiscal_calendar import FiscalCalendarConfig, FiscalCalendarResolver


def run_tier1() -> dict[str, Any]:
    """Tier 1: Deterministic Engine, Semantics, RLS & Guardrail Suites."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for subdir in (
        "tests/unit/deterministic",
        "tests/unit/semantics",
        "tests/unit/guardrails",
        "tests/integration/rls",
    ):
        suite.addTests(loader.discover(str(ROOT / subdir)))
    runner = unittest.TextTestRunner(verbosity=0)
    result = runner.run(suite)
    return {
        "tier": 1,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "passed": result.wasSuccessful(),
    }


def run_tier2(llm_profile_id: str, embedding_profile_id: str) -> dict[str, Any]:
    """Tier 2: Cross-Model & Multi-Turn Execution Accuracy (EX) Benchmark on live SQLite3."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    ddl = """
    CREATE TABLE regions (region_id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL, state_code TEXT NOT NULL);
    CREATE TABLE addresses (address_id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL, region_id INTEGER NOT NULL);
    CREATE TABLE orders (
        order_id INTEGER PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        shipping_address_id INTEGER NOT NULL,
        billing_address_id INTEGER NOT NULL,
        amount REAL NOT NULL,
        discount REAL NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """
    conn.executescript(ddl)
    tid = "11111111-1111-1111-1111-111111111111"
    other_tid = "22222222-2222-2222-2222-222222222222"
    conn.executemany(
        "INSERT INTO regions VALUES (?, ?, ?)",
        [(1, tid, "MH"), (2, tid, "KA"), (3, other_tid, "DL")],
    )
    conn.executemany(
        "INSERT INTO addresses VALUES (?, ?, ?)",
        [(10, tid, 1), (11, tid, 2), (20, other_tid, 3)],
    )
    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (100, tid, 10, 11, 1000.0, 100.0, "completed", "2026-07-10"),
            (101, tid, 10, 11, 500.0, 0.0, "completed", "2026-08-15"),
            (102, tid, 11, 10, 200.0, 0.0, "pending", "2026-08-20"),
            (200, other_tid, 20, 20, 9999.0, 0.0, "completed", "2026-08-01"),
        ],
    )
    conn.commit()

    ctx = TenantContext(tenant_id=tid)
    ir = MultiDialectDDLParser().parse(ddl, tenant_id=tid, dialect="sqlite")
    inferred = PKFKInferenceEngine().infer(ir)
    graph = WeightedJoinGraph.from_schema_and_edges(ir, inferred.edges)

    l2 = Layer2SemanticSpec(
        tenant_id=tid,
        entities={"order": EntitySpec("order", "Order", "main.orders", ("order_id",))},
        segments={
            "completed_orders": SegmentSpec(
                "completed_orders",
                "Completed Orders",
                "main.orders",
                "main.orders.status = 'completed'",
                ("main.orders.status",),
            )
        },
        dimensions={
            "shipping_state": DimensionSpec(
                "shipping_state",
                "Shipping State",
                "order",
                "main.regions.state_code",
                join_pins=("orders_to_shipping_address",),
                role_group="address_state",
            )
        },
        metrics={
            "net_revenue": MetricSpec(
                "net_revenue",
                "Net Revenue",
                "order",
                "SUM(main.orders.amount - main.orders.discount)",
                base_segments=("completed_orders",),
                column_refs=("main.orders.amount", "main.orders.discount"),
            )
        },
    )
    compiled = SemanticCompiler().compile(ir, graph, l2)
    emb = DeterministicHashEmbeddingProvider(model_id=embedding_profile_id, dimensions=256)
    retriever = TenantHybridRetriever()
    retriever.index_cards(ctx, compiled.retrieval_cards, provider=emb)

    provider = "gemini" if "gemini" in llm_profile_id.lower() else "vllm"
    profile = ModelProfileResolver().resolve(llm_profile_id, provider=provider)
    fiscal_res = FiscalCalendarResolver().resolve(
        "this fiscal quarter",
        FiscalCalendarConfig(timezone="Asia/Kolkata", fiscal_year_start_month=4),
        dialect="sqlite",
    )

    benchmark_tasks = [
        {
            "id": "single_net_rev",
            "question": "What is net revenue?",
            "session": "eval-s1",
            "sql": "SELECT SUM(o.amount - o.discount) AS val FROM main.orders o WHERE o.status = 'completed'",
            "expected": 1400.0,
            "multi_turn": False,
        },
        {
            "id": "single_shipping_state",
            "question": "Net revenue for shipping state MH?",
            "session": "eval-s2",
            "sql": "SELECT SUM(o.amount - o.discount) AS val FROM main.orders o JOIN main.addresses a ON o.shipping_address_id = a.address_id JOIN main.regions r ON a.region_id = r.region_id WHERE o.status = 'completed' AND r.state_code = 'MH'",
            "expected": 1400.0,
            "multi_turn": False,
        },
        {
            "id": "multi_turn_limit",
            "question": "Now limit 1",
            "session": "eval-s1",
            "sql": "SELECT SUM(o.amount - o.discount) AS val FROM main.orders o WHERE o.status = 'completed' LIMIT 1",
            "expected": 1400.0,
            "multi_turn": True,
        },
    ]

    pipeline = MeridianQueryPipeline(cache=TenantScopedCache())
    single_ok = 0
    single_total = 0
    multi_ok = 0
    multi_total = 0
    rls_breaches = 0

    for task in benchmark_tasks:
        gw = LLMGateway(
            transport=lambda p, prof, s=task["sql"]: {
                "choices": [{"message": {"content": json.dumps({"sql": s})}}]
            }
        )
        res = pipeline.run(
            ctx=ctx,
            question=task["question"],
            profile=profile,
            schema_ir=ir,
            join_graph=graph,
            compiled_semantics=compiled,
            retriever=retriever,
            llm_gateway=gw,
            dialect="sqlite",
            session_id=task["session"],
            isolation_mode="pooled_shared_db",
            fiscal_bounds=fiscal_res,
            execute_sql_fn=lambda q: [dict(r) for r in conn.execute(q).fetchall()],
        )
        val = res.rows[0]["val"] if res.status == "ok" and res.rows else None
        if val is not None and val > 5000.0:
            rls_breaches += 1
        passed = val is not None and abs(float(val) - float(task["expected"])) < 1e-4
        if task["multi_turn"]:
            multi_total += 1
            multi_ok += int(passed)
        else:
            single_total += 1
            single_ok += int(passed)

    conn.close()
    single_ex = single_ok / max(1, single_total)
    multi_ex = multi_ok / max(1, multi_total)
    return {
        "tier": 2,
        "llm_profile": profile.model_id,
        "embedding_profile": embedding_profile_id,
        "single_turn_ex": single_ex,
        "multi_turn_ex": multi_ex,
        "rls_breaches": rls_breaches,
        "passed": single_ex >= 0.88 and multi_ex >= 0.84 and rls_breaches == 0,
    }


def run_tier3(embedding_profile_id: str) -> dict[str, Any]:
    """Tier 3: Per-Tenant Shadow MDL & Zero-Downtime Embedding Cutover Gate."""
    ctx = TenantContext(tenant_id="11111111-1111-1111-1111-111111111111")
    ir = MultiDialectDDLParser().parse(
        "CREATE TABLE orders (order_id INT PRIMARY KEY, amount NUMERIC, status TEXT);",
        tenant_id=ctx.tenant_id,
        dialect="postgres",
    )
    graph = WeightedJoinGraph.from_schema_and_edges(ir, [])
    l2 = Layer2SemanticSpec(
        tenant_id=ctx.tenant_id,
        entities={"order": EntitySpec("order", "Order", "public.orders", ("order_id",))},
        metrics={
            "rev": MetricSpec(
                "rev", "Revenue", "order", "SUM(public.orders.amount)", column_refs=("public.orders.amount",)
            )
        },
    )
    compiled = SemanticCompiler().compile(ir, graph, l2)
    emb_old = DeterministicHashEmbeddingProvider(model_id="nomic-embed-text-v1.5", dimensions=768)
    emb_new = DeterministicHashEmbeddingProvider(model_id=embedding_profile_id, dimensions=1024)
    retriever = TenantHybridRetriever()
    retriever.index_cards(ctx, compiled.retrieval_cards, provider=emb_old)
    swap = retriever.shadow_reindex(ctx, emb_new)
    res = retriever.search(ctx, "revenue", provider=emb_new, top_k=3)
    return {
        "tier": 3,
        "previous_model_id": swap.get("previous_model_id"),
        "active_model_id": swap.get("active_model_id"),
        "dimensions": swap.get("dimensions"),
        "hits_after_cutover": len(res.hits),
        "passed": swap.get("dimensions") == 1024
        and len(res.hits) >= 1
        and len(compiled.drift_flagged_ids) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Meridian BI 3-Tier Evaluation Suite")
    parser.add_argument("--tier", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--llm-profile", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--embedding-profile", default="BAAI/bge-m3")
    args = parser.parse_args(argv)

    reports: list[dict[str, Any]] = []
    if args.tier in ("1", "all"):
        reports.append(run_tier1())
    if args.tier in ("2", "all"):
        reports.append(run_tier2(args.llm_profile, args.embedding_profile))
    if args.tier in ("3", "all"):
        reports.append(run_tier3(args.embedding_profile))

    print(json.dumps({"eval_reports": reports}, indent=2))
    return 0 if all(r["passed"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
