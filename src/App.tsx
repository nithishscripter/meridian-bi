import React, { useMemo, useState } from 'react';
import {
  Archive,
  BookOpen,
  Download,
  FileText,
  GitCompare,
  ListChecks,
  Menu,
  Search,
  Workflow,
  X,
} from 'lucide-react';
import { DOCS_BUNDLE } from './data/generatedDocs';
import { extractHeadings } from './components/MarkdownRenderer';
import { DocsReaderView } from './components/DocsReaderView';
import { PipelineExplorerView } from './components/PipelineExplorerView';
import { CritiqueMatrixView } from './components/CritiqueMatrixView';
import { ProgressTrackerView } from './components/ProgressTrackerView';

type WorkspaceView = 'docs' | 'explorer' | 'critique' | 'progress';

interface SearchResult {
  docId: string;
  docTitle: string;
  relPath: string;
  headingId: string;
  headingText: string;
  snippet: string;
}

function formatBytes(bytes: number): string {
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export default function App() {
  const [activeView, setActiveView] = useState<WorkspaceView>('docs');
  const [activeDocId, setActiveDocId] = useState<string>(DOCS_BUNDLE.docs[0].id);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [searchOpen, setSearchOpen] = useState<boolean>(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);
  const [scrollTargetHeading, setScrollTargetHeading] = useState<string | null>(null);

  const activeDoc = useMemo(
    () => DOCS_BUNDLE.docs.find((d) => d.id === activeDocId) ?? DOCS_BUNDLE.docs[0],
    [activeDocId],
  );

  // Build searchable heading & snippet index across all 5 docs
  const searchResults = useMemo<SearchResult[]>(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];
    const results: SearchResult[] = [];

    for (const doc of DOCS_BUNDLE.docs) {
      const headings = extractHeadings(doc.content);
      const lines = doc.content.split('\n');
      let currentHeadingId = headings[0]?.id ?? '';
      let currentHeadingText = doc.title;

      for (const line of lines) {
        const hMatch = /^#{2,3}\s+(.+)$/.exec(line.trim());
        if (hMatch) {
          const cleanText = hMatch[1].replace(/`/g, '').trim();
          const matchedHeading = headings.find((h) => h.text === cleanText);
          if (matchedHeading) {
            currentHeadingId = matchedHeading.id;
            currentHeadingText = matchedHeading.text;
          }
        }

        if (line.toLowerCase().includes(q)) {
          const alreadyHasSection = results.some(
            (r) => r.docId === doc.id && r.headingId === currentHeadingId,
          );
          if (!alreadyHasSection) {
            results.push({
              docId: doc.id,
              docTitle: doc.title,
              relPath: doc.relPath,
              headingId: currentHeadingId,
              headingText: currentHeadingText,
              snippet: line.replace(/[#*`]/g, '').trim().slice(0, 120),
            });
          }
          if (results.length >= 10) return results;
        }
      }
    }
    return results;
  }, [searchQuery]);

  const handleOpenSpecSection = (docId: string, headingHint: string) => {
    setActiveDocId(docId);
    setActiveView('docs');
    setScrollTargetHeading(headingHint);
    setSearchOpen(false);
    setSearchQuery('');
    setMobileMenuOpen(false);
  };

  const breadcrumbText =
    activeView === 'docs'
      ? `Meridian BI / ${activeDoc.relPath}`
      : activeView === 'explorer'
        ? 'Meridian BI / Pipeline Explorer'
        : activeView === 'progress'
          ? 'Meridian BI / Progress Tracker (M1 Done)'
          : 'Meridian BI / Draft Critique';

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between">
      <div className="space-y-6 p-4">
        {/* Brand */}
        <div className="flex items-center justify-between px-2 pt-1">
          <button
            type="button"
            onClick={() => {
              setActiveView('docs');
              setActiveDocId('agents');
              setMobileMenuOpen(false);
            }}
            className="text-left font-display text-base font-bold tracking-tight text-slate-950 whitespace-nowrap"
          >
            Meridian BI
          </button>
          <button
            type="button"
            aria-label="Close navigation"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded p-1 text-slate-500 hover:bg-slate-200/70 hover:text-slate-900 lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Workspace Modes */}
        <nav aria-label="Workspace views" className="space-y-1">
          <p className="px-2 pb-1 text-xs font-medium text-slate-500">Workspace</p>
          <button
            type="button"
            onClick={() => {
              setActiveView('docs');
              setMobileMenuOpen(false);
            }}
            className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-sm font-medium transition-colors whitespace-nowrap ${
              activeView === 'docs'
                ? 'bg-white text-blue-700 shadow-xs ring-1 ring-slate-200'
                : 'text-slate-700 hover:bg-slate-200/60 hover:text-slate-950'
            }`}
          >
            <BookOpen className="h-4 w-4 shrink-0" />
            <span>Documentation Suite</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveView('explorer');
              setMobileMenuOpen(false);
            }}
            className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-sm font-medium transition-colors whitespace-nowrap ${
              activeView === 'explorer'
                ? 'bg-white text-blue-700 shadow-xs ring-1 ring-slate-200'
                : 'text-slate-700 hover:bg-slate-200/60 hover:text-slate-950'
            }`}
          >
            <Workflow className="h-4 w-4 shrink-0" />
            <span>Pipeline Explorer</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveView('critique');
              setMobileMenuOpen(false);
            }}
            className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-sm font-medium transition-colors whitespace-nowrap ${
              activeView === 'critique'
                ? 'bg-white text-blue-700 shadow-xs ring-1 ring-slate-200'
                : 'text-slate-700 hover:bg-slate-200/60 hover:text-slate-950'
            }`}
          >
            <GitCompare className="h-4 w-4 shrink-0" />
            <span>Draft Critique</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveView('progress');
              setMobileMenuOpen(false);
            }}
            className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-sm font-medium transition-colors whitespace-nowrap ${
              activeView === 'progress'
                ? 'bg-white text-blue-700 shadow-xs ring-1 ring-slate-200'
                : 'text-slate-700 hover:bg-slate-200/60 hover:text-slate-950'
            }`}
          >
            <ListChecks className="h-4 w-4 shrink-0" />
            <span>Progress Tracker</span>
          </button>
        </nav>

        {/* 5 Generated Documentation Files */}
        <nav aria-label="Specification files" className="space-y-1 border-t border-slate-200 pt-5">
          <div className="flex items-center justify-between px-2 pb-1 text-xs text-slate-500">
            <span className="font-medium">Packaged Files</span>
            <span className="font-mono tabular-nums">{DOCS_BUNDLE.docs.length} docs</span>
          </div>
          {DOCS_BUNDLE.docs.map((doc) => {
            const selected = activeView === 'docs' && activeDocId === doc.id;
            return (
              <button
                key={doc.id}
                type="button"
                onClick={() => {
                  setActiveDocId(doc.id);
                  setActiveView('docs');
                  setMobileMenuOpen(false);
                  window.scrollTo({ top: 0, behavior: 'smooth' });
                }}
                className={`group flex w-full items-start gap-2.5 rounded-md px-2.5 py-2 text-left transition-colors ${
                  selected
                    ? 'bg-white text-slate-950 shadow-xs ring-1 ring-slate-200'
                    : 'text-slate-600 hover:bg-slate-200/60 hover:text-slate-950'
                }`}
              >
                <FileText
                  className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                    selected ? 'text-blue-700' : 'text-slate-400 group-hover:text-slate-600'
                  }`}
                />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[13px] font-medium">
                    {doc.chapter}. {doc.title}
                  </div>
                  <div className="flex items-center gap-1.5 font-mono text-[11px] text-slate-500 tabular-nums">
                    <span className="truncate">{doc.filename}</span>
                    <span aria-hidden="true">·</span>
                    <span className="shrink-0">{formatBytes(doc.byteSize)}</span>
                  </div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Archive Summary & Direct Downloads */}
      <div className="space-y-2 border-t border-slate-200 p-4">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
          <Archive className="h-3.5 w-3.5 text-slate-500" />
          <span>Antigravity Starter Kits</span>
        </div>
        <p className="text-xs text-slate-500 tabular-nums">
          Docs + M1 Python core ({DOCS_BUNDLE.m1BundleFiles.length} files · {formatBytes(DOCS_BUNDLE.m1BundleByteSize)})
        </p>
        <a
          href={DOCS_BUNDLE.m1BundleDownloadUrl}
          download={DOCS_BUNDLE.m1BundleFilename}
          className="flex w-full items-center justify-center gap-2 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 whitespace-nowrap"
        >
          <Download className="h-3.5 w-3.5" />
          <span>Download M1 Bundle (.zip)</span>
        </a>
        <a
          href={DOCS_BUNDLE.zipDownloadUrl}
          download={DOCS_BUNDLE.zipFilename}
          className="flex w-full items-center justify-center gap-2 rounded-md border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 whitespace-nowrap"
        >
          <Download className="h-3.5 w-3.5" />
          <span>Docs Only (bi-docs.zip)</span>
        </a>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-white text-slate-900">
      {/* Desktop Left Sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-[268px] border-r border-slate-200 bg-slate-50 lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/30"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-[280px] max-w-[85vw] border-r border-slate-200 bg-slate-50">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Wrapper */}
      <div className="flex min-h-screen flex-col lg:pl-[268px]">
        {/* Top Bar (SaaS Workspace Contract: Breadcrumb Left | Search + 1 Primary CTA Right) */}
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-4 border-b border-slate-200 bg-white/95 px-4 backdrop-blur-xs sm:px-6 lg:px-10">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 hover:text-slate-950 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="truncate font-mono text-xs text-slate-600">{breadcrumbText}</span>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {/* Live Cross-Doc Search */}
            <div className="relative hidden sm:block">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <input
                type="search"
                value={searchQuery}
                onFocus={() => setSearchOpen(true)}
                onBlur={() => window.setTimeout(() => setSearchOpen(false), 180)}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setSearchOpen(true);
                }}
                placeholder="Search 5 docs..."
                aria-label="Search across all 5 documentation files"
                className="w-52 rounded-md border border-slate-200 bg-slate-50 py-1.5 pr-3 pl-8 text-xs text-slate-900 placeholder:text-slate-400 transition-colors focus:border-blue-600 focus:bg-white focus:outline-none md:w-64"
              />

              {searchOpen && searchQuery.trim().length > 0 && (
                <div className="absolute right-0 mt-2 w-96 overflow-hidden rounded-lg border border-slate-200 bg-white shadow-lg">
                  {searchResults.length === 0 ? (
                    <div className="px-4 py-5 text-center text-xs text-slate-500">
                      No matching sections for “{searchQuery}”.
                    </div>
                  ) : (
                    <ul className="max-h-80 divide-y divide-slate-100 overflow-y-auto">
                      {searchResults.map((res, idx) => (
                        <li key={`${res.docId}-${res.headingId}-${idx}`}>
                          <button
                            type="button"
                            onMouseDown={(e) => {
                              e.preventDefault();
                              handleOpenSpecSection(res.docId, res.headingId);
                            }}
                            className="block w-full px-4 py-2.5 text-left transition-colors hover:bg-slate-50"
                          >
                            <div className="flex items-center justify-between gap-2 text-xs">
                              <span className="font-semibold text-slate-900 truncate">
                                {res.headingText}
                              </span>
                              <span className="font-mono text-[11px] text-slate-500 shrink-0">
                                {res.relPath}
                              </span>
                            </div>
                            <p className="mt-0.5 truncate text-xs text-slate-600">{res.snippet}</p>
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </div>

            {/* Single Primary Action */}
            <a
              href={DOCS_BUNDLE.zipDownloadUrl}
              download={DOCS_BUNDLE.zipFilename}
              className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download bi-docs.zip</span>
            </a>
          </div>
        </header>

        {/* Active View Viewport */}
        <main className="flex-1 bg-white">
          {activeView === 'docs' && (
            <DocsReaderView
              doc={activeDoc}
              allDocs={DOCS_BUNDLE.docs}
              onSelectDoc={(id) => setActiveDocId(id)}
              scrollTargetHeading={scrollTargetHeading}
              onClearScrollTarget={() => setScrollTargetHeading(null)}
            />
          )}
          {activeView === 'explorer' && <PipelineExplorerView />}
          {activeView === 'critique' && (
            <CritiqueMatrixView onOpenSpecSection={handleOpenSpecSection} />
          )}
          {activeView === 'progress' && (
            <ProgressTrackerView
              onOpenProgressDoc={() => {
                setActiveDocId('progress');
                setActiveView('docs');
                window.scrollTo({ top: 0, behavior: 'smooth' });
              }}
            />
          )}
        </main>
      </div>
    </div>
  );
}
