import React, { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, Copy, Download } from 'lucide-react';
import { SpecDoc } from '../data/generatedDocs';
import { extractHeadings, MarkdownRenderer } from './MarkdownRenderer';

interface DocsReaderViewProps {
  doc: SpecDoc;
  allDocs: SpecDoc[];
  onSelectDoc: (docId: string) => void;
  scrollTargetHeading?: string | null;
  onClearScrollTarget?: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export function DocsReaderView({
  doc,
  allDocs,
  onSelectDoc,
  scrollTargetHeading,
  onClearScrollTarget,
}: DocsReaderViewProps) {
  const [copiedDoc, setCopiedDoc] = useState(false);
  const [activeHeadingId, setActiveHeadingId] = useState<string>('');

  const headings = useMemo(() => extractHeadings(doc.content), [doc.content]);
  const currentIndex = allDocs.findIndex((item) => item.id === doc.id);
  const prevDoc = currentIndex > 0 ? allDocs[currentIndex - 1] : null;
  const nextDoc = currentIndex >= 0 && currentIndex < allDocs.length - 1 ? allDocs[currentIndex + 1] : null;

  useEffect(() => {
    setActiveHeadingId(headings[0]?.id ?? '');
  }, [doc.id, headings]);

  useEffect(() => {
    if (!scrollTargetHeading) return;
    const match = headings.find(
      (h) =>
        h.id === scrollTargetHeading ||
        h.text.toLowerCase().includes(scrollTargetHeading.toLowerCase()),
    );
    if (match) {
      window.requestAnimationFrame(() => {
        const el = document.getElementById(match.id);
        if (el) {
          el.scrollIntoView({ behavior: 'smooth', block: 'start' });
          setActiveHeadingId(match.id);
        }
      });
    }
    onClearScrollTarget?.();
  }, [scrollTargetHeading, headings, onClearScrollTarget]);

  useEffect(() => {
    if (headings.length === 0) return;
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.find((entry) => entry.isIntersecting);
        if (visible?.target?.id) {
          setActiveHeadingId(visible.target.id);
        }
      },
      { rootMargin: '-88px 0px -70% 0px', threshold: 0.1 },
    );

    headings.forEach((h) => {
      const el = document.getElementById(h.id);
      if (el) observer.observe(el);
    });

    return () => observer.disconnect();
  }, [headings]);

  const handleCopyMarkdown = async () => {
    try {
      await navigator.clipboard.writeText(doc.content);
      setCopiedDoc(true);
      window.setTimeout(() => setCopiedDoc(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  };

  const handleDownloadMarkdown = () => {
    const blob = new Blob([doc.content], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = doc.filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleJumpToHeading = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      setActiveHeadingId(id);
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-[1160px] items-start gap-12 px-6 py-8 lg:px-10">
      {/* Main editorial column */}
      <article className="min-w-0 flex-1 max-w-[760px]">
        <header className="mb-8 border-b border-slate-200 pb-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 tabular-nums">
              <span className="font-mono text-slate-700">{doc.relPath}</span>
              <span aria-hidden="true">·</span>
              <span>{formatBytes(doc.byteSize)}</span>
              <span aria-hidden="true">·</span>
              <span>{doc.wordCount.toLocaleString()} words</span>
              <span aria-hidden="true">·</span>
              <span>{doc.readMinutes} min read</span>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleCopyMarkdown}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-950 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 whitespace-nowrap shrink-0"
              >
                {copiedDoc ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                <span>{copiedDoc ? 'Copied Markdown' : 'Copy Markdown'}</span>
              </button>
              <button
                type="button"
                onClick={handleDownloadMarkdown}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-950 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 whitespace-nowrap shrink-0"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Download .md</span>
              </button>
            </div>
          </div>

          <p className="mt-3 text-sm leading-relaxed text-slate-600">{doc.summary}</p>
        </header>

        <MarkdownRenderer content={doc.content} />

        {/* Chapter navigation footer */}
        <nav
          aria-label="Chapter navigation"
          className="mt-14 grid grid-cols-1 gap-4 border-t border-slate-200 pt-8 sm:grid-cols-2"
        >
          {prevDoc ? (
            <button
              type="button"
              onClick={() => {
                onSelectDoc(prevDoc.id);
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
              className="group flex flex-col items-start rounded-lg border border-slate-200 bg-white p-4 text-left transition-colors hover:border-slate-300 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
            >
              <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                <ArrowLeft className="h-3.5 w-3.5 transition-transform group-hover:-translate-x-0.5" />
                Previous chapter
              </span>
              <span className="mt-1 text-sm font-semibold text-slate-900">
                {prevDoc.chapter}. {prevDoc.title}
              </span>
              <span className="mt-0.5 font-mono text-xs text-slate-500">{prevDoc.relPath}</span>
            </button>
          ) : (
            <div />
          )}

          {nextDoc ? (
            <button
              type="button"
              onClick={() => {
                onSelectDoc(nextDoc.id);
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
              className="group flex flex-col items-end rounded-lg border border-slate-200 bg-white p-4 text-right transition-colors hover:border-slate-300 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
            >
              <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                Next chapter
                <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
              </span>
              <span className="mt-1 text-sm font-semibold text-slate-900">
                {nextDoc.chapter}. {nextDoc.title}
              </span>
              <span className="mt-0.5 font-mono text-xs text-slate-500">{nextDoc.relPath}</span>
            </button>
          ) : (
            <div />
          )}
        </nav>
      </article>

      {/* Sticky right-hand Table of Contents */}
      <aside
        aria-label="On this page"
        className="sticky top-24 hidden w-60 shrink-0 xl:block"
      >
        <p className="text-xs font-semibold text-slate-900">On this page</p>
        <ul className="mt-3 space-y-2 border-l border-slate-200 pl-3.5 text-xs">
          {headings.map((heading) => {
            const isActive = activeHeadingId === heading.id;
            return (
              <li key={heading.id} className={heading.level === 3 ? 'pl-3' : ''}>
                <button
                  type="button"
                  onClick={() => handleJumpToHeading(heading.id)}
                  className={`block w-full text-left leading-snug transition-colors ${
                    isActive
                      ? 'font-medium text-blue-700'
                      : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {heading.text}
                </button>
              </li>
            );
          })}
        </ul>
      </aside>
    </div>
  );
}
