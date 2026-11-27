import React, { useState } from 'react';
import {
  CheckCircle2,
  Circle,
  Download,
  FileCode2,
  ArrowUpRight,
  Copy,
  Check,
} from 'lucide-react';
import { DOCS_BUNDLE } from '../data/generatedDocs';

interface MilestoneRow {
  code: string;
  title: string;
  owner: string;
  status: 'done' | 'next' | 'todo';
  completedTasks: number;
  totalTasks: number;
  verificationGate: string;
  modules: string[];
}

const MILESTONES: MilestoneRow[] = [
  {
    code: 'M0',
    title: 'Foundation, Docker Compose (Postgres 16 FORCE RLS + Redis), Envelope KMS Vault & Model Registry',
    owner: 'Completed (Architect Core)',
    status: 'done',
    completedTasks: 6,
    totalTasks: 6,
    verificationGate: 'python3 -m unittest discover -s tests/integration/rls -v (5/5 PASS)',
    modules: [
      'docker-compose.yml',
      'migrations/001_init_rls.sql',
      'meridian_bi/security/vault.py',
      'meridian_bi/security/isolation.py',
      'meridian_bi/models/registry.py',
      'meridian_bi/api/app.py',
    ],
  },
  {
    code: 'M1',
    title: 'Universal 10-RDBMS Core, Drift Diff, 4-Stage PK/FK Engine & Pinned Steiner Tree',
    owner: 'Completed (Architect Core)',
    status: 'done',
    completedTasks: 6,
    totalTasks: 6,
    verificationGate: 'python3 -m unittest discover -s tests/unit/deterministic -v (12/12 PASS incl. live SQLite3)',
    modules: [
      'meridian_bi/engine/dialects.py',
      'meridian_bi/engine/schema_ir.py',
      'meridian_bi/engine/ddl_parser.py',
      'meridian_bi/engine/live_profiler.py',
      'meridian_bi/engine/pk_fk_engine.py',
      'meridian_bi/engine/join_graph.py',
    ],
  },
  {
    code: 'M2',
    title: 'Composable Business Semantics, Fiscal Calendars (10 Dialects), Shadow-Reindex Retrieval & Ambiguity Gate',
    owner: 'Completed (Architect Core)',
    status: 'done',
    completedTasks: 5,
    totalTasks: 5,
    verificationGate: 'python3 -m unittest discover -s tests/unit/semantics -v (6/6 PASS + 2/2 E2E PASS)',
    modules: [
      'meridian_bi/semantics/composable_mdl.py',
      'meridian_bi/semantics/fiscal_calendar.py',
      'meridian_bi/retrieval/hybrid_index.py',
      'meridian_bi/retrieval/ambiguity_gate.py',
      'tests/integration/test_e2e_multi_rdbms_and_regression.py',
    ],
  },
  {
    code: 'M3',
    title: 'Adaptive M-Schema Packer, Multi-Turn Ledger, LLM Gateway & 6-Check sqlglot AST Gate',
    owner: 'Next Up for Hydrogen (Antigravity)',
    status: 'next',
    completedTasks: 0,
    totalTasks: 5,
    verificationGate: 'pytest tests/unit/guardrails tests/integration/pipeline',
    modules: ['meridian_bi/context/', 'meridian_bi/llm/', 'meridian_bi/guardrails/'],
  },
  {
    code: 'M4',
    title: 'Optional Cube Core Serving Adapter & Multi-Fact Symmetric Aggregates',
    owner: 'Hydrogen (Antigravity)',
    status: 'todo',
    completedTasks: 0,
    totalTasks: 2,
    verificationGate: 'pytest tests/integration/cube_adapter',
    modules: ['meridian_bi/adapters/cube_compiler.py'],
  },
  {
    code: 'M5',
    title: '3-Tier Cross-Model Evaluation Harness, Modeling UI & Load Verification',
    owner: 'Hydrogen (Antigravity)',
    status: 'todo',
    completedTasks: 0,
    totalTasks: 3,
    verificationGate: 'python3 eval/run_suite.py --tier all',
    modules: ['eval/run_suite.py', 'ui/modeling/'],
  },
];

const HYDROGEN_KICKOFF_PROMPT = `Read AGENTS.md and PROGRESS.md completely before writing code.
Milestones M0, M1 (including universal 10-RDBMS DialectRegistry), and M2 are already implemented and passing 25/25 automated tests (python3 -m unittest discover -s tests -v). Import and reuse meridian_bi/{security,models,engine,semantics,retrieval} directly without rewriting verified core logic.

Proceed with Milestone 3 (M3.1 through M3.5) ONLY:
1. Mark M3 tasks [~] IN_PROGRESS in PROGRESS.md.
2. Implement:
   - M3.1 Adaptive M-Schema Context Packer sized dynamically from ModelProfileResolver.effective_prompt_budget (prefix-cache aligned blocks),
   - M3.2 Tenant-scoped Redis Semantic/AST Query Cache & Multi-Turn Conversation State Ledger (t:{tenant_id}:session:{session_id}),
   - M3.3 Model-Agnostic LLM Gateway adapters (vLLM/OpenAI-compat, Gemini, Anthropic, Ollama) honoring inferred reasoning protocols & structured output modes,
   - M3.4 6-check sqlglot AST Gatekeeper (read-only, catalog verify, PII deny/mask, pooled-DB AST RLS injection, chasm check, LIMIT 1000) across all 10 RDBMS dialects in DialectRegistry,
   - M3.5 Dialect pre-flight EXPLAIN cost dry-runs, bounded surgical repair loop, and empty-result diagnostic analyzer.
3. Run python3 -m unittest discover -s tests -v (plus new M3 tests) until 100% green with zero regressions.
4. Update PROGRESS.md checkboxes to [x] DONE and append a dated row to the Agent Handoff Log before ending your turn.`;

function formatBytes(bytes: number): string {
  return `${(bytes / 1024).toFixed(1)} KB`;
}

interface ProgressTrackerViewProps {
  onOpenProgressDoc: () => void;
}

export function ProgressTrackerView({ onOpenProgressDoc }: ProgressTrackerViewProps) {
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const totalTasks = MILESTONES.reduce((sum, m) => sum + m.totalTasks, 0);
  const doneTasks = MILESTONES.reduce((sum, m) => sum + m.completedTasks, 0);
  const pct = Math.round((doneTasks / totalTasks) * 100);

  const handleCopyPrompt = async () => {
    try {
      await navigator.clipboard.writeText(HYDROGEN_KICKOFF_PROMPT);
      setCopiedPrompt(true);
      window.setTimeout(() => setCopiedPrompt(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className="mx-auto w-full max-w-[1160px] px-6 py-8 lg:px-10">
      {/* Header */}
      <div className="flex flex-col justify-between gap-4 border-b border-slate-200 pb-6 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-950">
            Milestone Progression Tracker
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-600">
            Tracks M0–M5 delivery across verified core modules and Hydrogen handoff tasks. Enforced via{' '}
            <code className="font-mono text-xs">AGENTS.md</code> §5 so every agent updates{' '}
            <code className="font-mono text-xs">PROGRESS.md</code> after finishing each task.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenProgressDoc}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-950 whitespace-nowrap shrink-0"
          >
            <span>Open PROGRESS.md</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </button>
          <a
            href={DOCS_BUNDLE.m1BundleDownloadUrl}
            download={DOCS_BUNDLE.m1BundleFilename}
            className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-800 whitespace-nowrap shrink-0"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Download M0–M2 Starter Bundle ({formatBytes(DOCS_BUNDLE.m1BundleByteSize)})</span>
          </a>
        </div>
      </div>

      {/* Summary Strip */}
      <div className="mt-6 grid grid-cols-1 gap-6 border-b border-slate-200 pb-6 sm:grid-cols-4 tabular-nums">
        <div>
          <div className="text-xs text-slate-500">Overall Completion</div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-950">
            {doneTasks} / {totalTasks} tasks ({pct}%)
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Verified Core (M0 + M1 + M2)</div>
          <div className="mt-1 inline-flex items-center gap-1.5 text-sm font-semibold text-emerald-700">
            <CheckCircle2 className="h-4 w-4" />
            <span>25/25 Tests Passing</span>
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Next Handoff Milestone</div>
          <div className="mt-1 text-sm font-semibold text-blue-700">
            M3 · M-Schema, LLM Gateway &amp; AST Gate
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Packaged Starter Bundle</div>
          <div className="mt-1 font-mono text-sm font-medium text-slate-900">
            {DOCS_BUNDLE.m1BundleFiles.length} files · {formatBytes(DOCS_BUNDLE.m1BundleByteSize)}
          </div>
        </div>
      </div>

      {/* Milestone Table */}
      <div className="mt-8 overflow-x-auto rounded-lg border border-slate-200">
        <table className="w-full border-collapse text-left text-xs">
          <thead className="border-b border-slate-200 bg-slate-50 text-slate-700">
            <tr>
              <th className="w-20 px-4 py-3 font-semibold">Phase</th>
              <th className="px-4 py-3 font-semibold">Scope &amp; Key Modules</th>
              <th className="w-44 px-4 py-3 font-semibold">Owner</th>
              <th className="w-24 px-4 py-3 text-right font-semibold">Tasks</th>
              <th className="w-32 px-4 py-3 font-semibold">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 bg-white">
            {MILESTONES.map((m) => (
              <tr key={m.code} className="hover:bg-slate-50/70">
                <td className="px-4 py-4 align-top font-mono text-sm font-bold text-slate-950">
                  {m.code}
                </td>
                <td className="px-4 py-4 align-top">
                  <div className="text-sm font-semibold text-slate-900">{m.title}</div>
                  <div className="mt-1 font-mono text-[11.5px] text-slate-500">
                    Gate: {m.verificationGate}
                  </div>
                  <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-slate-600">
                    {m.modules.map((mod) => (
                      <span key={mod} className="inline-flex items-center gap-1">
                        <FileCode2 className="h-3 w-3 text-slate-400" />
                        {mod}
                      </span>
                    ))}
                  </div>
                </td>
                <td className="px-4 py-4 align-top text-slate-700">{m.owner}</td>
                <td className="px-4 py-4 text-right align-top font-mono font-medium text-slate-900 tabular-nums">
                  {m.completedTasks} / {m.totalTasks}
                </td>
                <td className="px-4 py-4 align-top whitespace-nowrap">
                  {m.status === 'done' && (
                    <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-700">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Done
                    </span>
                  )}
                  {m.status === 'next' && (
                    <span className="inline-flex items-center gap-1.5 font-semibold text-blue-700">
                      <Circle className="h-3.5 w-3.5" />
                      Next Up
                    </span>
                  )}
                  {m.status === 'todo' && (
                    <span className="inline-flex items-center gap-1.5 font-medium text-slate-500">
                      <Circle className="h-3.5 w-3.5" />
                      Todo
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Ready-to-Paste Hydrogen Handoff Prompt */}
      <div className="mt-8 rounded-lg border border-slate-200 bg-slate-50 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-950">
              Ready-to-Paste Hydrogen Kickoff Prompt (Antigravity — Milestone 3)
            </h2>
            <p className="mt-0.5 text-xs text-slate-600">
              Unzip <code className="font-mono">meridian-m1-bundle.zip</code> (contains full verified M0 + M1 + M2 code, 10-RDBMS dialects, RLS migrations, and 25 tests) into Antigravity and paste this prompt to start Milestone 3.
            </p>
          </div>
          <button
            type="button"
            onClick={handleCopyPrompt}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-100 whitespace-nowrap shrink-0"
          >
            {copiedPrompt ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
            <span>{copiedPrompt ? 'Copied Prompt' : 'Copy Kickoff Prompt'}</span>
          </button>
        </div>
        <pre className="mt-3 overflow-x-auto rounded-lg bg-slate-950 p-4 font-mono text-[12.5px] leading-relaxed text-slate-200">
          <code>{HYDROGEN_KICKOFF_PROMPT}</code>
        </pre>
      </div>
    </div>
  );
}
