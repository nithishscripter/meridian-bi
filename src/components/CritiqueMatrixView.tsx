import React from 'react';
import { ArrowUpRight } from 'lucide-react';
import { CRITIQUE_ROWS } from '../data/pipelineData';

interface CritiqueMatrixViewProps {
  onOpenSpecSection: (docId: string, headingHint: string) => void;
}

export function CritiqueMatrixView({ onOpenSpecSection }: CritiqueMatrixViewProps) {
  return (
    <div className="mx-auto w-full max-w-[1160px] px-6 py-8 lg:px-10">
      <header className="border-b border-slate-200 pb-6">
        <h1 className="text-2xl font-bold tracking-tight text-slate-950">
          Previous Draft Critique &amp; Architectural Upgrades
        </h1>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-slate-600">
          The initial architecture draft established the right high-level thesis—offloading schema
          pruning, PK/FK discovery, and join pathfinding to deterministic engines. Below are the
          ten production upgrades incorporated across the five generated specification files,
          including model-agnostic capability inference, pluggable dimension-safe embeddings,
          composable join-pinned business semantics, and pre-LLM ambiguity checks.
        </p>
      </header>

      <div className="mt-8 overflow-x-auto rounded-lg border border-slate-200">
        <table className="w-full border-collapse text-left text-sm">
          <thead className="border-b border-slate-200 bg-slate-50 text-xs text-slate-700">
            <tr>
              <th className="w-44 px-4 py-3 font-semibold">Architectural Area</th>
              <th className="px-4 py-3 font-semibold">Previous Draft Baseline</th>
              <th className="px-4 py-3 font-semibold">Production Gap</th>
              <th className="px-4 py-3 font-semibold">Upgraded Meridian BI Spec</th>
              <th className="w-48 px-4 py-3 font-semibold">Spec Reference</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 bg-white text-[13.5px]">
            {CRITIQUE_ROWS.map((row) => (
              <tr key={row.dimension} className="hover:bg-slate-50/70">
                <td className="px-4 py-4 align-top font-semibold text-slate-950">
                  {row.dimension}
                </td>
                <td className="px-4 py-4 align-top text-slate-600">{row.previousDraft}</td>
                <td className="px-4 py-4 align-top text-slate-700">{row.gapIdentified}</td>
                <td className="px-4 py-4 align-top font-medium text-slate-900">
                  {row.upgradedDesign}
                </td>
                <td className="px-4 py-4 align-top">
                  <button
                    type="button"
                    onClick={() => onOpenSpecSection(row.docId, row.sectionHint.replace(/^Section \d+:\s*/, ''))}
                    className="inline-flex items-center gap-1 font-mono text-xs font-medium text-blue-700 transition-colors hover:text-blue-900 hover:underline whitespace-nowrap"
                  >
                    <span>{row.docLabel}</span>
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                  <div className="mt-1 text-xs text-slate-500">{row.sectionHint}</div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
