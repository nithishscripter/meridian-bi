import React, { useMemo, useState } from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  XCircle,
  GitBranch,
  Layers,
  ShieldCheck,
  SlidersHorizontal,
  ArrowRight,
  Cpu,
} from 'lucide-react';
import {
  EMBEDDING_PROFILES,
  MODEL_PROFILES,
  OFFLINE_SCENARIOS,
  ONLINE_TURNS,
} from '../data/pipelineData';

type Plane = 'offline' | 'online';
type OnlineStage = 1 | 2 | 3 | 4 | 5 | 6;

export function PipelineExplorerView() {
  const [plane, setPlane] = useState<Plane>('online');

  // Offline plane state
  const [scenarioId, setScenarioId] = useState<string>(OFFLINE_SCENARIOS[0].id);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.9);
  const [layerOutputMode, setLayerOutputMode] = useState<'mdl' | 'cube'>('mdl');

  // Online plane state (Model-Agnostic + Configurable Embeddings)
  const [modelId, setModelId] = useState<string>(MODEL_PROFILES[0].id);
  const [embeddingId, setEmbeddingId] = useState<string>(EMBEDDING_PROFILES[0].id);
  const [turn, setTurn] = useState<1 | 2>(1);
  const [stage, setStage] = useState<OnlineStage>(4);
  const [pruneColumns, setPruneColumns] = useState<boolean>(true);
  const [servingAdapter, setServingAdapter] = useState<'mdl_sqlglot' | 'cube_adapter'>('mdl_sqlglot');

  const activeModel = useMemo(
    () => MODEL_PROFILES.find((m) => m.id === modelId) ?? MODEL_PROFILES[0],
    [modelId],
  );
  const activeEmbedding = useMemo(
    () => EMBEDDING_PROFILES.find((e) => e.id === embeddingId) ?? EMBEDDING_PROFILES[0],
    [embeddingId],
  );

  const onlineStages: { id: OnlineStage; label: string; latency: string }[] = useMemo(
    () => [
      { id: 1, label: '01. Cache & Ledger', latency: '2 ms' },
      { id: 2, label: '02. Retrieval & Gate', latency: `${activeEmbedding.latencyMs + 22} ms` },
      { id: 3, label: '03. Pinned Steiner', latency: '0.4 ms' },
      { id: 4, label: '04. Adaptive M-Schema', latency: '4 ms' },
      { id: 5, label: '05. LLM Gateway', latency: activeModel.estLatencySec },
      { id: 6, label: '06. sqlglot AST Gate', latency: '110 ms' },
    ],
    [activeEmbedding.latencyMs, activeModel.estLatencySec],
  );

  const activeScenario = useMemo(
    () => OFFLINE_SCENARIOS.find((s) => s.id === scenarioId) ?? OFFLINE_SCENARIOS[0],
    [scenarioId],
  );

  const edgeBuckets = useMemo(() => {
    const reviewFloor = Math.max(0.5, Number((confidenceThreshold - 0.25).toFixed(2)));
    const classified = activeScenario.edges.map((edge) => {
      if (edge.source === 'explicit' || edge.source === 'manual' || edge.confidence >= confidenceThreshold) {
        return { ...edge, status: 'auto_active' as const };
      }
      if (edge.confidence >= reviewFloor) {
        return { ...edge, status: 'pending_review' as const };
      }
      return { ...edge, status: 'rejected' as const };
    });
    return {
      reviewFloor,
      classified,
      autoActiveCount: classified.filter((e) => e.status === 'auto_active').length,
      pendingCount: classified.filter((e) => e.status === 'pending_review').length,
      rejectedCount: classified.filter((e) => e.status === 'rejected').length,
    };
  }, [activeScenario, confidenceThreshold]);

  const activeTurn = ONLINE_TURNS[turn];

  const totalTokens = useMemo(() => {
    const exampleBonus = activeModel.tier === 'compact_floor' ? 0 : 280;
    const schemaPart = pruneColumns
      ? activeTurn.tokens.prunedSchemaTokens
      : activeTurn.tokens.unprunedSchemaTokens + (turn === 2 ? 1860 : 0);
    return (
      activeTurn.tokens.systemAndFiscalTokens +
      schemaPart +
      activeTurn.tokens.joinsAndMetricsTokens +
      activeTurn.tokens.stateAndExamplesTokens +
      exampleBonus
    );
  }, [activeTurn, pruneColumns, turn, activeModel.tier]);

  const tokenReductionPct = useMemo(() => {
    return (((activeTurn.tokens.rawDdlTokens - totalTokens) / activeTurn.tokens.rawDdlTokens) * 100).toFixed(1);
  }, [activeTurn.tokens.rawDdlTokens, totalTokens]);

  const withinModelBudget = totalTokens <= activeModel.promptCeiling;

  return (
    <div className="mx-auto w-full max-w-[1160px] px-6 py-8 lg:px-10">
      {/* Header & Plane Switcher */}
      <div className="flex flex-col justify-between gap-4 border-b border-slate-200 pb-6 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-950">
            Dual-Plane Architecture Explorer
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-600">
            Switch LLM and embedding models to see how <code className="font-mono text-xs">ModelProfileResolver</code>{' '}
            auto-infers budgets and protocols, and inspect composable join-pinned semantics and deterministic PK/FK scoring.
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Architecture plane"
          className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 shrink-0"
        >
          <button
            type="button"
            role="tab"
            aria-selected={plane === 'online'}
            onClick={() => setPlane('online')}
            className={`rounded-md px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              plane === 'online'
                ? 'bg-white text-slate-950 shadow-xs'
                : 'text-slate-600 hover:text-slate-950'
            }`}
          >
            Online Query Plane (Model-Agnostic)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={plane === 'offline'}
            onClick={() => setPlane('offline')}
            className={`rounded-md px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              plane === 'offline'
                ? 'bg-white text-slate-950 shadow-xs'
                : 'text-slate-600 hover:text-slate-950'
            }`}
          >
            Offline PK/FK &amp; Semantics Plane
          </button>
        </div>
      </div>

      {plane === 'offline' ? (
        <div className="mt-8 space-y-8">
          {/* Scenario selector & threshold controls */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <p className="text-xs font-semibold text-slate-900">Select Tenant Ingestion Scenario</p>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {OFFLINE_SCENARIOS.map((sc) => {
                  const selected = sc.id === activeScenario.id;
                  return (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => setScenarioId(sc.id)}
                      className={`rounded-md border px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        selected
                          ? 'border-blue-700 bg-blue-50/70 text-blue-800'
                          : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                      }`}
                    >
                      {sc.label}
                    </button>
                  );
                })}
              </div>
              <p className="mt-3 text-sm leading-relaxed text-slate-600">{activeScenario.summary}</p>
              <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-500 tabular-nums">
                <span>
                  Source:{' '}
                  <strong className="font-medium text-slate-800">
                    {activeScenario.sourceMode === 'live_db' ? 'Live DB + Incremental Diff' : 'Raw DDL Only (sqlglot)'}
                  </strong>
                </span>
                <span aria-hidden="true">·</span>
                <span>
                  Dialect: <strong className="font-medium text-slate-800">{activeScenario.dialect}</strong>
                </span>
                <span aria-hidden="true">·</span>
                <span>{activeScenario.tableCount} tables</span>
                <span aria-hidden="true">·</span>
                <span>{activeScenario.columnCount} columns</span>
                <span aria-hidden="true">·</span>
                <span>{activeScenario.explicitFkCount} explicit FKs</span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50 p-5 lg:col-span-5">
              <div className="flex items-center justify-between">
                <label
                  htmlFor="pkfk-threshold"
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500" />
                  Auto-Active Confidence Threshold
                </label>
                <span className="font-mono text-sm font-semibold text-blue-700 tabular-nums">
                  ≥ {confidenceThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="pkfk-threshold"
                type="range"
                min={0.7}
                max={0.98}
                step={0.01}
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                className="mt-3 w-full accent-blue-700"
              />
              <div className="mt-2 flex justify-between font-mono text-[11px] text-slate-500 tabular-nums">
                <span>0.70 (Permissive)</span>
                <span>0.90 (Recommended)</span>
                <span>0.98 (Strict)</span>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-3 border-t border-slate-200 pt-4 text-xs tabular-nums">
                <div>
                  <div className="text-slate-500">Auto-Active</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-emerald-700">
                    {edgeBuckets.autoActiveCount}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Pending Review</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-amber-700">
                    {edgeBuckets.pendingCount}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Rejected</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-rose-700">
                    {edgeBuckets.rejectedCount}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* 4-Stage Deterministic PK/FK Candidate Table */}
          <div>
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-950">
                4-Stage PK/FK Scoring &amp; Governance Matrix
              </h2>
              <span className="text-xs text-slate-500 tabular-nums">
                Review band: {edgeBuckets.reviewFloor.toFixed(2)} – {(confidenceThreshold - 0.01).toFixed(2)}
              </span>
            </div>

            <div className="mt-3 overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-slate-700">
                  <tr>
                    <th className="px-4 py-3 font-semibold">Candidate Join Edge</th>
                    <th className="px-4 py-3 font-semibold">Pattern &amp; Source</th>
                    <th className="px-4 py-3 text-right font-semibold">Log / Explicit</th>
                    <th className="px-4 py-3 text-right font-semibold">IND Sample</th>
                    <th className="px-4 py-3 text-right font-semibold">Lexical</th>
                    <th className="px-4 py-3 text-right font-semibold">Score</th>
                    <th className="px-4 py-3 text-right font-semibold">Graph Weight</th>
                    <th className="px-4 py-3 font-semibold">Governance</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 bg-white">
                  {edgeBuckets.classified.map((edge) => (
                    <tr key={edge.id} className="hover:bg-slate-50/70">
                      <td className="px-4 py-3 align-top">
                        <div className="font-mono text-[12.5px] font-medium text-slate-900">
                          {edge.joinClause}
                        </div>
                        {edge.predicateClause && (
                          <div className="mt-0.5 font-mono text-[11.5px] text-blue-700">
                            WHERE {edge.predicateClause}
                          </div>
                        )}
                        <div className="mt-1 text-[12px] text-slate-500">{edge.note}</div>
                      </td>
                      <td className="px-4 py-3 align-top text-slate-700 whitespace-nowrap">
                        <div>
                          {edge.edgeType.replace('_', ' ')} · {edge.cardinality}
                        </div>
                        <div className="mt-0.5 text-[11.5px] text-slate-500">
                          source: {edge.source}
                          {edge.roleAlias ? ` · alias: ${edge.roleAlias}` : ''}
                        </div>
                      </td>
                      <td className="px-4 py-3 text-right align-top font-mono text-slate-700 tabular-nums">
                        {edge.signals.explicitOrLog.toFixed(2)}
                      </td>
                      <td className="px-4 py-3 text-right align-top font-mono text-slate-700 tabular-nums">
                        {edge.signals.indScore === null ? 'N/A (DDL)' : edge.signals.indScore.toFixed(2)}
                      </td>
                      <td className="px-4 py-3 text-right align-top font-mono text-slate-700 tabular-nums">
                        {edge.signals.lexicalAffinity.toFixed(2)}
                      </td>
                      <td className="px-4 py-3 text-right align-top font-mono font-semibold text-slate-950 tabular-nums">
                        {edge.confidence.toFixed(2)}
                      </td>
                      <td className="px-4 py-3 text-right align-top font-mono text-slate-700 tabular-nums">
                        {edge.edgeWeight.toFixed(2)}
                      </td>
                      <td className="px-4 py-3 align-top whitespace-nowrap">
                        {edge.status === 'auto_active' && (
                          <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            Auto-Active
                          </span>
                        )}
                        {edge.status === 'pending_review' && (
                          <span className="inline-flex items-center gap-1.5 font-medium text-amber-700">
                            <AlertTriangle className="h-3.5 w-3.5" />
                            Pending Review
                          </span>
                        )}
                        {edge.status === 'rejected' && (
                          <span className="inline-flex items-center gap-1.5 font-medium text-rose-700">
                            <XCircle className="h-3.5 w-3.5" />
                            Rejected
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* 3-Layer Composable Semantic Output */}
          <div>
            <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
              <div>
                <h2 className="text-base font-semibold text-slate-950">
                  Layer 2/3 Composable Business Semantics &amp; Join Pinning
                </h2>
                <p className="text-xs text-slate-500">
                  Authored via Visual Pickers, NL-to-MDL Draft, or 1-Click Save-from-Chat; validated against Layer 1 on every drift sync.
                </p>
              </div>
              <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 shrink-0">
                <button
                  type="button"
                  onClick={() => setLayerOutputMode('mdl')}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    layerOutputMode === 'mdl'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-950'
                  }`}
                >
                  Composable MDL Spec (Default)
                </button>
                <button
                  type="button"
                  onClick={() => setLayerOutputMode('cube')}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    layerOutputMode === 'cube'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 hover:text-slate-950'
                  }`}
                >
                  Optional Cube Core Adapter
                </button>
              </div>
            </div>

            <div className="mt-3 overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
              <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-4 py-2 font-mono text-xs text-slate-400">
                <span>
                  {layerOutputMode === 'mdl'
                    ? 'layer2_composable_semantics.yaml'
                    : 'layer3_compiled_cube_adapter.yml'}
                </span>
                <span>{activeScenario.dialect}</span>
              </div>
              <pre className="overflow-x-auto p-4 font-mono text-[13px] leading-relaxed text-slate-200">
                <code>
                  {layerOutputMode === 'mdl'
                    ? activeScenario.mdlYamlSnippet
                    : activeScenario.cubeCompiledSnippet}
                </code>
              </pre>
            </div>
          </div>
        </div>
      ) : (
        <div className="mt-8 space-y-8">
          {/* Dynamic Model & Embedding Configuration Bar */}
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-5">
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-6">
                <label htmlFor="llm-profile-select" className="block text-xs font-semibold text-slate-900">
                  Configured LLM Profile (Auto-Inferred by ModelProfileResolver)
                </label>
                <select
                  id="llm-profile-select"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-blue-600 focus:outline-none"
                >
                  {MODEL_PROFILES.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label} — {m.provider}
                    </option>
                  ))}
                </select>
              </div>

              <div className="lg:col-span-6">
                <label htmlFor="emb-profile-select" className="block text-xs font-semibold text-slate-900">
                  Configured Embedding Provider (Dimension-Safe HNSW)
                </label>
                <select
                  id="emb-profile-select"
                  value={embeddingId}
                  onChange={(e) => setEmbeddingId(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-blue-600 focus:outline-none"
                >
                  {EMBEDDING_PROFILES.map((emb) => (
                    <option key={emb.id} value={emb.id}>
                      {emb.label} — {emb.runtime}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Auto-inferred runtime parameter strip */}
            <div className="mt-4 grid grid-cols-2 gap-4 border-t border-slate-200 pt-4 text-xs sm:grid-cols-4">
              <div>
                <div className="text-slate-500">Inferred Prompt Cap</div>
                <div className="mt-0.5 font-mono font-semibold text-slate-950 tabular-nums">
                  {activeModel.promptCeiling.toLocaleString()}t · max {activeModel.maxTables} tables
                </div>
              </div>
              <div>
                <div className="text-slate-500">Reasoning Protocol</div>
                <div className="mt-0.5 font-mono text-[11.5px] font-medium text-slate-900">
                  {activeModel.reasoningProtocol}
                </div>
              </div>
              <div>
                <div className="text-slate-500">Structured Output</div>
                <div className="mt-0.5 font-medium text-slate-900">{activeModel.structuredOutput}</div>
              </div>
              <div>
                <div className="text-slate-500">Vector Index &amp; Reranker</div>
                <div className="mt-0.5 font-mono text-[11.5px] font-medium text-slate-900 tabular-nums">
                  {activeEmbedding.dim}d · {activeEmbedding.reranker}
                </div>
              </div>
            </div>
          </div>

          {/* Multi-turn selector + Adaptive Prompt Budget */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-8">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs font-semibold text-slate-900">
                  Simulate Multi-Turn Analytical Session
                </p>
                <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1">
                  <button
                    type="button"
                    onClick={() => setTurn(1)}
                    className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      turn === 1 ? 'bg-white text-slate-950 shadow-xs' : 'text-slate-600 hover:text-slate-950'
                    }`}
                  >
                    Turn 1 · Composed Metric + Pin
                  </button>
                  <button
                    type="button"
                    onClick={() => setTurn(2)}
                    className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      turn === 2 ? 'bg-white text-slate-950 shadow-xs' : 'text-slate-600 hover:text-slate-950'
                    }`}
                  >
                    Turn 2 · Swap Role Pin + Grain
                  </button>
                </div>
              </div>

              <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-4">
                <div className="text-xs text-slate-500">{activeTurn.classification}</div>
                <p className="mt-1.5 text-base font-semibold text-slate-950">
                  “{activeTurn.userQuestion}”
                </p>
              </div>
            </div>

            {/* Adaptive Prompt Envelope */}
            <div className="rounded-lg border border-slate-200 bg-white p-4 lg:col-span-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-900">Adaptive Prompt Envelope</span>
                <span
                  className={`font-mono text-xs font-semibold tabular-nums ${
                    withinModelBudget ? 'text-emerald-700' : 'text-rose-700'
                  }`}
                >
                  {withinModelBudget
                    ? `Within ${(activeModel.promptCeiling / 1000).toFixed(1)}K Cap`
                    : `Over ${(activeModel.promptCeiling / 1000).toFixed(1)}K Cap`}
                </span>
              </div>
              <div className="mt-2 flex items-baseline gap-2 tabular-nums">
                <span className="font-mono text-2xl font-bold text-slate-950">
                  {totalTokens.toLocaleString()}
                </span>
                <span className="text-xs text-slate-500">
                  tokens (vs {activeTurn.tokens.rawDdlTokens.toLocaleString()} raw DDL · −{tokenReductionPct}%)
                </span>
              </div>
              <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className={`h-full transition-all duration-200 ${
                    withinModelBudget ? 'bg-blue-700' : 'bg-rose-600'
                  }`}
                  style={{ width: `${Math.min(100, (totalTokens / activeModel.promptCeiling) * 100)}%` }}
                />
              </div>
              <div className="mt-3 flex items-center justify-between text-xs">
                <label className="inline-flex cursor-pointer items-center gap-2 text-slate-700">
                  <input
                    type="checkbox"
                    checked={pruneColumns}
                    onChange={(e) => setPruneColumns(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-slate-300 accent-blue-700"
                  />
                  <span>Deterministic column &amp; history pruning</span>
                </label>
              </div>
            </div>
          </div>

          {/* 6-Stage Interactive Pipeline Stepper */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
            {onlineStages.map((st) => {
              const active = stage === st.id;
              return (
                <button
                  key={st.id}
                  type="button"
                  onClick={() => setStage(st.id)}
                  className={`flex flex-col items-start rounded-lg border px-3.5 py-3 text-left transition-colors ${
                    active
                      ? 'border-blue-700 bg-blue-50/70 text-blue-900'
                      : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                  }`}
                >
                  <span className="text-xs font-semibold whitespace-nowrap">{st.label}</span>
                  <span className="mt-1 font-mono text-[11px] text-slate-500 tabular-nums">
                    {st.latency}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Active Stage Detail Panel */}
          <div className="rounded-lg border border-slate-200 bg-white p-6">
            {stage === 1 && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-base font-semibold text-slate-950">
                    Stage 1: Semantic Query Cache &amp; Redis Conversation State Ledger
                  </h2>
                  <span className="font-mono text-xs text-slate-500">
                    Key: t:acme-retail:session:sess_84a1
                  </span>
                </div>
                <p className="text-sm text-slate-600">
                  Identical normalized intents hit Redis in under 50ms without calling any LLM. On a cache
                  miss, the State Ledger supplies compact structured state (~250 tokens) including active
                  segments and pinned join roles.
                </p>
                <pre className="overflow-x-auto rounded-lg bg-slate-950 p-4 font-mono text-[13px] leading-relaxed text-slate-200">
                  <code>{activeTurn.stateLedgerJson}</code>
                </pre>
              </div>
            )}

            {stage === 2 && (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-base font-semibold text-slate-950">
                    Stage 2: Pluggable Hybrid Retrieval, Reranking &amp; Pre-LLM Ambiguity Gate
                  </h2>
                  <span className="font-mono text-xs text-slate-500">
                    Index: {activeEmbedding.indexExpr}
                  </span>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-xs">
                  <div className="inline-flex items-center gap-1.5 font-semibold text-emerald-700">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    <span>{activeTurn.ambiguityCheck.summary}</span>
                  </div>
                  <p className="mt-1 text-slate-600">{activeTurn.ambiguityCheck.note}</p>
                </div>
                <div className="divide-y divide-slate-200 border-t border-slate-200">
                  {activeTurn.retrievalHits.map((hit) => (
                    <div key={hit.channel} className="py-3.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-slate-900">{hit.channel}</span>
                        <span className="font-mono text-slate-500 tabular-nums">{hit.latencyMs} ms</span>
                      </div>
                      <ul className="mt-2 space-y-1 text-sm text-slate-700">
                        {hit.items.map((item, idx) => (
                          <li key={idx} className="font-mono text-[12.5px] text-slate-700">
                            • {item}
                          </li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {stage === 3 && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="inline-flex items-center gap-2 text-base font-semibold text-slate-950">
                    <GitBranch className="h-4 w-4 text-blue-700" />
                    Stage 3: Pinned Weighted Steiner Tree Join Resolver (rustworkx)
                  </h2>
                  <span className="font-mono text-xs text-slate-500 tabular-nums">
                    Solved in {activeTurn.steinerGraph.solverTimeMs} ms
                  </span>
                </div>
                <p className="text-sm text-slate-600">
                  Semantic join pins lock at weight <code className="font-mono text-xs">0.01</code> before
                  running Steiner Tree pathfinding. Bridge action:{' '}
                  <strong className="font-medium text-slate-900">{activeTurn.steinerGraph.injectedBridge}</strong>.
                </p>

                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="border-b border-slate-200 bg-slate-50 text-slate-700">
                      <tr>
                        <th className="px-4 py-2.5 font-semibold">Hop</th>
                        <th className="px-4 py-2.5 font-semibold">Exact Verified ON Clause</th>
                        <th className="px-4 py-2.5 font-semibold">Cardinality</th>
                        <th className="px-4 py-2.5 font-semibold">Source</th>
                        <th className="px-4 py-2.5 text-right font-semibold">Weight</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 bg-white">
                      {activeTurn.steinerGraph.resolvedPaths.map((p, idx) => (
                        <tr key={idx}>
                          <td className="px-4 py-2.5 font-mono text-slate-900 whitespace-nowrap">
                            {p.from} <ArrowRight className="mx-1 inline h-3 w-3 text-slate-400" /> {p.to}
                          </td>
                          <td className="px-4 py-2.5 font-mono text-blue-800">{p.on}</td>
                          <td className="px-4 py-2.5 font-mono text-slate-700">{p.cardinality}</td>
                          <td className="px-4 py-2.5 text-slate-600">{p.source}</td>
                          <td className="px-4 py-2.5 text-right font-mono font-semibold text-slate-900 tabular-nums">
                            {p.weight.toFixed(2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {stage === 4 && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="inline-flex items-center gap-2 text-base font-semibold text-slate-950">
                    <Layers className="h-4 w-4 text-blue-700" />
                    Stage 4: Adaptive M-Schema Context Packer
                  </h2>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600 tabular-nums">
                    <span>Tier: <strong>{activeModel.tier}</strong></span>
                    <span aria-hidden="true">·</span>
                    <span>Cap: <strong>{activeModel.promptCeiling.toLocaleString()}t</strong></span>
                    <span aria-hidden="true">·</span>
                    <span>Cache: <strong>{activeModel.prefixCache}</strong></span>
                  </div>
                </div>
                <pre className="overflow-x-auto rounded-lg bg-slate-950 p-4 font-mono text-[13px] leading-relaxed text-slate-200">
                  <code>{pruneColumns ? activeTurn.mSchemaPruned : activeTurn.mSchemaUnpruned}</code>
                </pre>
              </div>
            )}

            {stage === 5 && (
              <div className="space-y-5">
                <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
                  <h2 className="inline-flex items-center gap-2 text-base font-semibold text-slate-950">
                    <Cpu className="h-4 w-4 text-blue-700" />
                    Stage 5: Model-Agnostic LLM Gateway ({activeModel.label})
                  </h2>
                  <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => setServingAdapter('mdl_sqlglot')}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        servingAdapter === 'mdl_sqlglot'
                          ? 'bg-white text-slate-950 shadow-xs'
                          : 'text-slate-600 hover:text-slate-950'
                      }`}
                    >
                      MDL + sqlglot SQL
                    </button>
                    <button
                      type="button"
                      onClick={() => setServingAdapter('cube_adapter')}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        servingAdapter === 'cube_adapter'
                          ? 'bg-white text-slate-950 shadow-xs'
                          : 'text-slate-600 hover:text-slate-950'
                      }`}
                    >
                      Cube Core SQL Adapter
                    </button>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
                  <span>Reasoning: <strong className="font-mono text-slate-900">{activeModel.reasoningProtocol}</strong></span>
                  <span aria-hidden="true">·</span>
                  <span>Budget: <strong className="font-mono text-slate-900">{activeModel.thinkingBudget}</strong></span>
                  <span aria-hidden="true">·</span>
                  <span>Output: <strong className="text-slate-900">{activeModel.structuredOutput}</strong></span>
                  <span aria-hidden="true">·</span>
                  <span>Max Retries: <strong className="font-mono text-slate-900">{activeModel.repairRetries}</strong></span>
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-slate-700">
                    Normalized Reasoning / Plan Trace
                  </p>
                  <pre className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-4 font-mono text-[12.5px] leading-relaxed text-slate-700">
                    <code>{activeTurn.modelThinking}</code>
                  </pre>
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-slate-700">
                    Generated {servingAdapter === 'mdl_sqlglot' ? 'PostgreSQL 16' : 'Cube SQL API'} Output
                  </p>
                  <pre className="overflow-x-auto rounded-lg bg-slate-950 p-4 font-mono text-[13px] leading-relaxed text-slate-200">
                    <code>
                      {servingAdapter === 'mdl_sqlglot'
                        ? activeTurn.generatedSqlMdl
                        : activeTurn.generatedSqlCube}
                    </code>
                  </pre>
                </div>
              </div>
            )}

            {stage === 6 && (
              <div className="space-y-4">
                <h2 className="inline-flex items-center gap-2 text-base font-semibold text-slate-950">
                  <ShieldCheck className="h-4 w-4 text-emerald-700" />
                  Stage 6: sqlglot AST Gatekeeper, Cost Dry-Run &amp; Empty-Result Diagnostics
                </h2>
                <p className="text-sm text-slate-600">
                  Regardless of which LLM generated the SQL, every query passes identical static AST
                  verification, pooled-DB RLS injection, PII policy enforcement, and dialect cost checks.
                </p>
                <div className="divide-y divide-slate-200 border-t border-slate-200">
                  {activeTurn.astChecks.map((chk) => (
                    <div
                      key={chk.check}
                      className="flex flex-col justify-between gap-2 py-3 sm:flex-row sm:items-center"
                    >
                      <div>
                        <div className="text-sm font-medium text-slate-900">{chk.check}</div>
                        <div className="text-xs text-slate-600">{chk.detail}</div>
                      </div>
                      <span
                        className={`inline-flex items-center gap-1.5 text-xs font-semibold whitespace-nowrap shrink-0 ${
                          chk.status === 'pass' ? 'text-emerald-700' : 'text-blue-700'
                        }`}
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        {chk.status === 'pass' ? 'Passed' : 'AST Rewritten'}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
