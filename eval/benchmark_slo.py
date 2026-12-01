#!/usr/bin/env python3
"""Load & Latency SLO Benchmark (M5.3).

Verifies P95 latency SLOs at 30 concurrent users:
  - Cache-miss pipeline <= 3,800 ms
  - Semantic cache-hit <= 80 ms
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
    EntitySpec,
    Layer2SemanticSpec,
    MetricSpec,
    SemanticCompiler,
)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(0.95 * len(s)))
    return s[idx]


def run_slo_benchmark(concurrency: int = 30, requests_per_worker: int = 3) -> dict[str, Any]:
    tid = "11111111-1111-1111-1111-111111111111"
    ctx = TenantContext(tenant_id=tid)
    ddl = "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, tenant_id TEXT, amount REAL);"
    ir = MultiDialectDDLParser().parse(ddl, tenant_id=tid, dialect="sqlite")
    graph = WeightedJoinGraph.from_schema_and_edges(ir, PKFKInferenceEngine().infer(ir).edges)
    l2 = Layer2SemanticSpec(
        tenant_id=tid,
        entities={"order": EntitySpec("order", "Order", "main.orders", ("order_id",))},
        metrics={
            "rev": MetricSpec(
                "rev", "Revenue", "order", "SUM(main.orders.amount)", column_refs=("main.orders.amount",)
            )
        },
    )
    compiled = SemanticCompiler().compile(ir, graph, l2)
    emb = DeterministicHashEmbeddingProvider(dimensions=256)
    retriever = TenantHybridRetriever()
    retriever.index_cards(ctx, compiled.retrieval_cards, provider=emb)
    profile = ModelProfileResolver().resolve("google/gemma-4-26B-A4B-it", provider="vllm")
    gw = LLMGateway(
        transport=lambda p, prof: {
            "choices": [{"message": {"content": '{"sql": "SELECT SUM(o.amount) AS rev FROM main.orders o"}'}}]
        }
    )

    pipeline = MeridianQueryPipeline(cache=TenantScopedCache())
    miss_latencies: list[float] = []
    hit_latencies: list[float] = []

    def _worker(worker_id: int) -> None:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, tenant_id TEXT, amount REAL)")
        conn.execute("INSERT INTO orders VALUES (1, ?, 250.0)", (tid,))
        for r in range(requests_per_worker):
            q = f"What is revenue? worker={worker_id} req={r}"
            t0 = time.perf_counter()
            res_miss = pipeline.run(
                ctx=ctx,
                question=q,
                profile=profile,
                schema_ir=ir,
                join_graph=graph,
                compiled_semantics=compiled,
                retriever=retriever,
                llm_gateway=gw,
                dialect="sqlite",
                execute_sql_fn=lambda sql: [dict(row) for row in conn.execute(sql).fetchall()],
            )
            miss_latencies.append((time.perf_counter() - t0) * 1000.0)
            assert res_miss.status == "ok" and not res_miss.cache_hit

            t1 = time.perf_counter()
            res_hit = pipeline.run(
                ctx=ctx,
                question=q,
                profile=profile,
                schema_ir=ir,
                join_graph=graph,
                compiled_semantics=compiled,
                retriever=retriever,
                llm_gateway=gw,
                dialect="sqlite",
            )
            hit_latencies.append((time.perf_counter() - t1) * 1000.0)
            assert res_hit.status == "ok" and res_hit.cache_hit
        conn.close()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(_worker, range(concurrency)))

    p95_miss = round(_p95(miss_latencies), 3)
    p95_hit = round(_p95(hit_latencies), 3)
    return {
        "concurrency": concurrency,
        "total_miss_queries": len(miss_latencies),
        "total_hit_queries": len(hit_latencies),
        "p95_cache_miss_ms": p95_miss,
        "p95_cache_hit_ms": p95_hit,
        "slo_miss_target_ms": 3800.0,
        "slo_hit_target_ms": 80.0,
        "passed": p95_miss <= 3800.0 and p95_hit <= 80.0,
    }


if __name__ == "__main__":
    report = run_slo_benchmark()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
