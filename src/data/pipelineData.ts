export interface ModelProfile {
  id: string;
  label: string;
  provider: string;
  tier: 'compact_floor' | 'mid_weight' | 'frontier_cloud';
  activeParams: string;
  promptCeiling: number;
  maxTables: number;
  goldenExamples: number;
  reasoningProtocol: string;
  thinkingBudget: string;
  structuredOutput: string;
  prefixCache: string;
  repairRetries: number;
  estLatencySec: string;
}

export interface EmbeddingProfile {
  id: string;
  label: string;
  runtime: string;
  dim: number;
  indexExpr: string;
  latencyMs: number;
  reranker: string;
}

export const MODEL_PROFILES: ModelProfile[] = [
  {
    id: 'gemma4-26b-a4b',
    label: 'Gemma 4 26B-A4B (Floor Option)',
    provider: 'vLLM (Local / Self-Hosted)',
    tier: 'compact_floor',
    activeParams: '~4B active (26B MoE)',
    promptCeiling: 3500,
    maxTables: 6,
    goldenExamples: 2,
    reasoningProtocol: '<|channel>thought (gemma4 parser)',
    thinkingBudget: '768 tokens',
    structuredOutput: 'vLLM Guided JSON Grammar',
    prefixCache: 'vLLM APC (Blocks 1–2 pinned)',
    repairRetries: 2,
    estLatencySec: '2.4 s',
  },
  {
    id: 'qwen3-32b',
    label: 'Qwen 3 32B (Mid-Weight Local)',
    provider: 'vLLM / SGLang',
    tier: 'mid_weight',
    activeParams: '32B dense',
    promptCeiling: 5000,
    maxTables: 10,
    goldenExamples: 4,
    reasoningProtocol: '<think> tags (qwen3 parser)',
    thinkingBudget: '1,024 tokens',
    structuredOutput: 'vLLM Guided JSON Schema',
    prefixCache: 'vLLM APC / RadixAttention',
    repairRetries: 2,
    estLatencySec: '3.1 s',
  },
  {
    id: 'llama3-70b',
    label: 'Llama 3.3 70B (Non-Thinking Dense)',
    provider: 'vLLM / Ollama',
    tier: 'mid_weight',
    activeParams: '70B dense',
    promptCeiling: 4800,
    maxTables: 10,
    goldenExamples: 3,
    reasoningProtocol: 'JSON "plan" field fallback',
    thinkingBudget: 'N/A (inline plan)',
    structuredOutput: 'OpenAI-Compat json_schema',
    prefixCache: 'vLLM Automatic Prefix Cache',
    repairRetries: 2,
    estLatencySec: '3.6 s',
  },
  {
    id: 'gemini-frontier',
    label: 'Frontier Cloud LLM (Gemini / Claude / GPT)',
    provider: 'Managed Cloud API',
    tier: 'frontier_cloud',
    activeParams: 'Frontier class',
    promptCeiling: 6000,
    maxTables: 12,
    goldenExamples: 4,
    reasoningProtocol: 'Native API thinkingConfig / reasoning_effort',
    thinkingBudget: '1,536 tokens',
    structuredOutput: 'Native response_schema / strict tool call',
    prefixCache: 'Provider Explicit / Auto Cache',
    repairRetries: 1,
    estLatencySec: '2.9 s',
  },
];

export const EMBEDDING_PROFILES: EmbeddingProfile[] = [
  {
    id: 'bge-m3',
    label: 'BAAI/bge-m3 (1024d Self-Hosted)',
    runtime: 'HuggingFace TEI / vLLM',
    dim: 1024,
    indexExpr: 'halfvec(1024) WHERE embedding_dim = 1024',
    latencyMs: 14,
    reranker: 'BAAI/bge-reranker-v2-m3 (+12ms)',
  },
  {
    id: 'nomic-embed',
    label: 'nomic-embed-text-v1.5 (768d Lightweight)',
    runtime: 'Ollama / CPU TEI',
    dim: 768,
    indexExpr: 'halfvec(768) WHERE embedding_dim = 768',
    latencyMs: 8,
    reranker: 'BM25 + RRF Fusion (Reranker Off)',
  },
  {
    id: 'gemini-embed',
    label: 'gemini-embedding-001 (1536d Cloud MRL)',
    runtime: 'Managed Cloud API',
    dim: 1536,
    indexExpr: 'halfvec(1536) WHERE embedding_dim = 1536',
    latencyMs: 28,
    reranker: 'BAAI/bge-reranker-v2-m3 (+12ms)',
  },
];

export interface CandidateEdge {
  id: string;
  srcTable: string;
  dstTable: string;
  joinClause: string;
  predicateClause?: string;
  roleAlias?: string;
  cardinality: '1:1' | 'N:1' | '1:N';
  edgeType: 'single' | 'composite' | 'role_playing' | 'polymorphic' | 'bridge';
  source: 'explicit' | 'log_mined' | 'inferred' | 'manual';
  signals: {
    explicitOrLog: number;
    indScore: number | null;
    lexicalAffinity: number;
    typeExactness: number;
  };
  confidence: number;
  edgeWeight: number;
  note: string;
}

export interface OfflineScenario {
  id: string;
  label: string;
  sourceMode: 'live_db' | 'ddl_only';
  dialect: string;
  summary: string;
  tableCount: number;
  columnCount: number;
  explicitFkCount: number;
  edges: CandidateEdge[];
  mdlYamlSnippet: string;
  cubeCompiledSnippet: string;
}

export const OFFLINE_SCENARIOS: OfflineScenario[] = [
  {
    id: 'ecommerce-live',
    label: 'E-Commerce Live DB (Zero Explicit FKs)',
    sourceMode: 'live_db',
    dialect: 'PostgreSQL 16',
    summary:
      'High-volume OLTP replica stripped of foreign key constraints. Incremental drift sync + Query-log AST mining + Bloom IND recover implicit joins, role-playing billing/shipping addresses, and M:N bridges.',
    tableCount: 142,
    columnCount: 980,
    explicitFkCount: 0,
    edges: [
      {
        id: 'e1',
        srcTable: 'public.orders',
        dstTable: 'public.accounts',
        joinClause: 'orders.account_id = accounts.id',
        cardinality: 'N:1',
        edgeType: 'single',
        source: 'log_mined',
        signals: { explicitOrLog: 0.96, indScore: 0.99, lexicalAffinity: 0.95, typeExactness: 1.0 },
        confidence: 0.97,
        edgeWeight: 0.2,
        note: 'Mined in 1,420 historical SELECT queries; 99.4% Bloom IND match.',
      },
      {
        id: 'e2',
        srcTable: 'public.accounts',
        dstTable: 'public.regions',
        joinClause: 'accounts.region_id = regions.id',
        cardinality: 'N:1',
        edgeType: 'single',
        source: 'inferred',
        signals: { explicitOrLog: 0.0, indScore: 1.0, lexicalAffinity: 0.94, typeExactness: 1.0 },
        confidence: 0.92,
        edgeWeight: 0.5,
        note: '100% inclusion across 1,000 sampled keys; INT exact match.',
      },
      {
        id: 'e3',
        srcTable: 'public.orders',
        dstTable: 'public.addresses',
        joinClause: 'orders.shipping_address_id = addresses.id',
        roleAlias: 'shipping_address',
        cardinality: 'N:1',
        edgeType: 'role_playing',
        source: 'inferred',
        signals: { explicitOrLog: 0.84, indScore: 0.98, lexicalAffinity: 0.89, typeExactness: 1.0 },
        confidence: 0.92,
        edgeWeight: 0.01,
        note: 'Pinned by Layer 2 dimension "shipping_state" -> routing weight locked at 0.01.',
      },
      {
        id: 'e4',
        srcTable: 'public.order_tags',
        dstTable: 'public.tags',
        joinClause: 'order_tags.tag_id = tags.id',
        cardinality: 'N:1',
        edgeType: 'bridge',
        source: 'inferred',
        signals: { explicitOrLog: 0.45, indScore: 0.97, lexicalAffinity: 0.92, typeExactness: 1.0 },
        confidence: 0.81,
        edgeWeight: 1.1,
        note: 'Bridge table detected (composite PK order_id + tag_id); queued for 1-click review.',
      },
      {
        id: 'e5',
        srcTable: 'public.orders',
        dstTable: 'public.products',
        joinClause: 'orders.legacy_ref_id = products.id',
        cardinality: 'N:1',
        edgeType: 'single',
        source: 'inferred',
        signals: { explicitOrLog: 0.0, indScore: 0.72, lexicalAffinity: 0.25, typeExactness: 1.0 },
        confidence: 0.54,
        edgeWeight: 2.5,
        note: 'Rejected by anti-triviality & weak lexical affinity; disabled in Layer 2 MDL.',
      },
    ],
    mdlYamlSnippet: `# Layer 2 Composable Business Semantics (Generated from UI / NL Draft / Save-from-Chat)
version: "2.2"
tenant_id: "acme-retail"
serving_mode: "mdl_sqlglot"

segments:
  - id: "completed_orders"
    column_refs: ["public.orders.status"]
    sql_predicate: "public.orders.status = 'completed'"
  - id: "enterprise_accounts"
    column_refs: ["public.accounts.plan_tier"]
    sql_predicate: "public.accounts.plan_tier = 'ENT_PRO'"

dimensions:
  - id: "shipping_state"
    synonyms: ["delivery state", "shipped region"]
    column_refs: ["public.regions.state_code"]
    join_pins: ["orders_to_shipping_address", "addresses_to_regions"]

metrics:
  - id: "net_revenue"
    column_refs: ["public.orders.amount", "public.orders.discount"]
    sql_expr: "SUM(public.orders.amount - COALESCE(public.orders.discount, 0))"
    apply_segments: ["completed_orders"]
  - id: "aov"
    composed_from: ["net_revenue", "completed_order_count"]
    sql_expr: "{net_revenue} / NULLIF({completed_order_count}, 0)"`,
    cubeCompiledSnippet: `# Auto-compiled by Layer 3 MDL -> Cube Core Adapter
cubes:
  - name: orders
    sql_table: public.orders
    segments:
      - name: completed_orders
        sql: "{CUBE}.status = 'completed'"
    joins:
      - name: accounts
        relationship: many_to_one
        sql: "{CUBE}.account_id = {accounts}.id"
      - name: shipping_address
        relationship: many_to_one
        sql: "{CUBE}.shipping_address_id = {shipping_address}.id"
    measures:
      - name: net_revenue
        type: sum
        sql: "amount - COALESCE(discount, 0)"
        filters:
          - sql: "{CUBE}.status = 'completed'"
      - name: aov
        type: number
        sql: "{net_revenue} / NULLIF({completed_order_count}, 0)"`,
  },
  {
    id: 'saas-ddl-polymorphic',
    label: 'SaaS Raw DDL + Polymorphic Events',
    sourceMode: 'ddl_only',
    dialect: 'Snowflake SQL',
    summary:
      'Pure .sql DDL upload with no live database connection. sqlglot AST parses DDL definitions, detects composite tenant keys and polymorphic (entity_type, entity_id) discriminators.',
    tableCount: 64,
    columnCount: 512,
    explicitFkCount: 8,
    edges: [
      {
        id: 's1',
        srcTable: 'analytics.subscriptions',
        dstTable: 'analytics.workspaces',
        joinClause: 'subscriptions.workspace_id = workspaces.id',
        cardinality: 'N:1',
        edgeType: 'single',
        source: 'explicit',
        signals: { explicitOrLog: 1.0, indScore: null, lexicalAffinity: 1.0, typeExactness: 1.0 },
        confidence: 1.0,
        edgeWeight: 0.1,
        note: 'Explicit REFERENCES clause extracted from Snowflake DDL.',
      },
      {
        id: 's2',
        srcTable: 'analytics.audit_events',
        dstTable: 'analytics.invoices',
        joinClause: 'audit_events.entity_id = invoices.id',
        predicateClause: "audit_events.entity_type = 'Invoice'",
        cardinality: 'N:1',
        edgeType: 'polymorphic',
        source: 'inferred',
        signals: { explicitOrLog: 0.6, indScore: null, lexicalAffinity: 0.91, typeExactness: 1.0 },
        confidence: 0.88,
        edgeWeight: 0.8,
        note: 'Paired (entity_type, entity_id) discriminator detected from DDL comments & CHECK constraint.',
      },
      {
        id: 's3',
        srcTable: 'analytics.invoice_lines',
        dstTable: 'analytics.invoices',
        joinClause: 'invoice_lines.org_id = invoices.org_id AND invoice_lines.invoice_no = invoices.invoice_no',
        cardinality: 'N:1',
        edgeType: 'composite',
        source: 'inferred',
        signals: { explicitOrLog: 0.85, indScore: null, lexicalAffinity: 0.95, typeExactness: 1.0 },
        confidence: 0.93,
        edgeWeight: 0.4,
        note: '2-column composite key (org_id, invoice_no) matched via UNIQUE index arity blocking.',
      },
      {
        id: 's4',
        srcTable: 'analytics.usage_meters',
        dstTable: 'analytics.workspaces',
        joinClause: 'usage_meters.ws_uuid = workspaces.uuid',
        cardinality: 'N:1',
        edgeType: 'single',
        source: 'inferred',
        signals: { explicitOrLog: 0.0, indScore: null, lexicalAffinity: 0.82, typeExactness: 1.0 },
        confidence: 0.74,
        edgeWeight: 0.5,
        note: 'Abbreviation expansion (ws -> workspace) in DDL-only mode; surfaced for review.',
      },
    ],
    mdlYamlSnippet: `version: "2.2"
tenant_id: "cloudpulse-saas"
serving_mode: "mdl_sqlglot"

segments:
  - id: "active_subscriptions"
    column_refs: ["analytics.subscriptions.state"]
    sql_predicate: "analytics.subscriptions.state = 'active'"

metrics:
  - id: "active_mrr"
    column_refs: ["analytics.subscriptions.monthly_amount_usd"]
    sql_expr: "SUM(analytics.subscriptions.monthly_amount_usd)"
    apply_segments: ["active_subscriptions"]

pii_policies:
  - column: "analytics.users.email"
    action: "mask"`,
    cubeCompiledSnippet: `# Cube Core Adapter activates automatically when a live Snowflake
# read-only connection is vaulted via KMS; compiled preview below:
cubes:
  - name: invoice_lines
    sql_table: analytics.invoice_lines
    joins:
      - name: invoices
        relationship: many_to_one
        sql: >
          {CUBE}.org_id = {invoices}.org_id
          AND {CUBE}.invoice_no = {invoices}.invoice_no`,
  },
  {
    id: 'finance-multifact',
    label: 'Multi-Fact Finance + Fiscal Calendar',
    sourceMode: 'live_db',
    dialect: 'BigQuery',
    summary:
      'Dual fact tables (orders + refunds) sharing accounts dimension. Demonstrates chasm-trap edge penalty in MDL mode and automatic symmetric aggregate compilation in Cube mode.',
    tableCount: 96,
    columnCount: 740,
    explicitFkCount: 2,
    edges: [
      {
        id: 'f1',
        srcTable: 'finance.orders',
        dstTable: 'finance.accounts',
        joinClause: 'orders.account_id = accounts.account_id',
        cardinality: 'N:1',
        edgeType: 'single',
        source: 'log_mined',
        signals: { explicitOrLog: 0.98, indScore: 0.99, lexicalAffinity: 1.0, typeExactness: 1.0 },
        confidence: 0.99,
        edgeWeight: 0.2,
        note: 'BigQuery INFORMATION_SCHEMA.JOBS mined edge (3,810 joins).',
      },
      {
        id: 'f2',
        srcTable: 'finance.refunds',
        dstTable: 'finance.accounts',
        joinClause: 'refunds.account_id = accounts.account_id',
        cardinality: 'N:1',
        edgeType: 'single',
        source: 'log_mined',
        signals: { explicitOrLog: 0.91, indScore: 0.98, lexicalAffinity: 1.0, typeExactness: 1.0 },
        confidence: 0.96,
        edgeWeight: 0.2,
        note: 'Second N:1 fact converging on accounts -> triggers Chasm Trap Guard when queried with orders.',
      },
      {
        id: 'f3',
        srcTable: 'finance.gl_entries',
        dstTable: 'finance.cost_centers',
        joinClause: 'gl_entries.entity_code = cost_centers.entity_code AND gl_entries.cc_code = cost_centers.cc_code',
        cardinality: 'N:1',
        edgeType: 'composite',
        source: 'manual',
        signals: { explicitOrLog: 1.0, indScore: 1.0, lexicalAffinity: 0.94, typeExactness: 1.0 },
        confidence: 1.0,
        edgeWeight: 0.1,
        note: 'Layer 2 manual composite join locked at routing weight 0.10.',
      },
      {
        id: 'f4',
        srcTable: 'finance.refunds',
        dstTable: 'finance.orders',
        joinClause: 'refunds.original_order_id = orders.order_id',
        cardinality: 'N:1',
        edgeType: 'role_playing',
        source: 'inferred',
        signals: { explicitOrLog: 0.55, indScore: 0.96, lexicalAffinity: 0.87, typeExactness: 1.0 },
        confidence: 0.86,
        edgeWeight: 0.5,
        note: 'Pending review: direct fact-to-fact link avoids chasm fan-out on account-level joins.',
      },
    ],
    mdlYamlSnippet: `version: "2.2"
tenant_id: "finledger-enterprise"
serving_mode: "cube_adapter"

calendar:
  timezone: "Europe/London"
  fiscal_year_start_month: 4
  week_start_day: "monday"

metrics:
  - id: "gross_bookings"
    column_refs: ["finance.orders.net_gbp"]
    sql_expr: "SUM(finance.orders.net_gbp)"
  - id: "total_refunds"
    column_refs: ["finance.refunds.refund_gbp"]
    sql_expr: "SUM(finance.refunds.refund_gbp)"
  - id: "net_retained_bookings"
    composed_from: ["gross_bookings", "total_refunds"]
    sql_expr: "{gross_bookings} - COALESCE({total_refunds}, 0)"`,
    cubeCompiledSnippet: `# Multi-Fact View compiled for Cube Core Symmetric Aggregates
views:
  - name: executive_revenue_view
    cubes:
      - join_path: accounts
        includes: [account_id, segment, region_code]
      - join_path: accounts.orders
        includes: [gross_bookings, order_count]
      - join_path: accounts.refunds
        includes: [total_refunds, refund_count]
# Cube computes separate pre-aggregated subqueries per fact cube,
# guaranteeing zero row multiplication across orders + refunds.`,
  },
];

export interface OnlineTurnData {
  turn: 1 | 2;
  userQuestion: string;
  classification: string;
  stateLedgerJson: string;
  retrievalHits: {
    channel: string;
    latencyMs: number;
    items: string[];
  }[];
  ambiguityCheck: {
    triggered: boolean;
    summary: string;
    note: string;
  };
  steinerGraph: {
    retrievedTables: string[];
    injectedBridge: string;
    resolvedPaths: { from: string; to: string; on: string; cardinality: string; weight: number; source: string }[];
    solverTimeMs: number;
  };
  tokens: {
    rawDdlTokens: number;
    prunedSchemaTokens: number;
    unprunedSchemaTokens: number;
    systemAndFiscalTokens: number;
    joinsAndMetricsTokens: number;
    stateAndExamplesTokens: number;
  };
  mSchemaPruned: string;
  mSchemaUnpruned: string;
  modelThinking: string;
  generatedSqlMdl: string;
  generatedSqlCube: string;
  astChecks: {
    check: string;
    status: 'pass' | 'rewritten';
    detail: string;
  }[];
}

export const ONLINE_TURNS: Record<1 | 2, OnlineTurnData> = {
  1: {
    turn: 1,
    userQuestion: 'What was our AOV and net revenue for enterprise accounts shipped to Maharashtra last fiscal quarter?',
    classification: 'New Analytical Query (Turn 1 — Composed Metric + Pinned Shipping Join)',
    stateLedgerJson: `{
  "turn_index": 1,
  "mode": "new_topic",
  "active_tables": ["public.orders", "public.accounts", "public.addresses", "public.regions"],
  "active_metrics": ["aov", "net_revenue", "completed_order_count"],
  "active_segments": ["completed_orders", "enterprise_accounts"],
  "active_join_pins": ["orders_to_shipping_address", "addresses_to_regions"],
  "active_filters": [
    "regions.state_code = 'MH'",
    "orders.created_at >= '2026-07-01 00:00:00+05:30'",
    "orders.created_at < '2026-10-01 00:00:00+05:30'"
  ]
}`,
    retrievalHits: [
      {
        channel: 'Composable Semantics (Metrics, Segments & Join Pins)',
        latencyMs: 7,
        items: [
          'Composed Metric: aov -> {net_revenue} / NULLIF({completed_order_count}, 0) [inherits segment: completed_orders]',
          'Segment: enterprise_accounts -> accounts.plan_tier = \'ENT_PRO\'',
          'Join-Pinned Dimension: shipping_state ("shipped to") -> pins orders_to_shipping_address (wt 0.01)',
        ],
      },
      {
        channel: 'Hybrid Schema Search (Active Embedding + BM25 RRF)',
        latencyMs: 18,
        items: ['Top tables: public.orders (0.95), public.accounts (0.89), public.regions (0.88)'],
      },
      {
        channel: 'Enum Literal Grounding (pg_trgm) & Fiscal Resolver',
        latencyMs: 9,
        items: [
          '"Maharashtra" -> regions.state_code = \'MH\' (alias match 1.00)',
          'FY2027 Q2 (Asia/Kolkata, Apr-Mar FY): >= 2026-07-01 AND < 2026-10-01',
        ],
      },
      {
        channel: 'Golden SQL Few-Shot (Active Embedding Model)',
        latencyMs: 11,
        items: ['Matched Q: "Monthly net revenue for SMB accounts this fiscal year" (cosine 0.84)'],
      },
    ],
    ambiguityCheck: {
      triggered: false,
      summary: 'Cleared Ambiguity Gate — Zero Collisions',
      note: 'Phrase "shipped to" bound cleanly to shipping_state (pinning orders.shipping_address_id instead of billing_address_id); composed metric AOV expanded deterministically.',
    },
    steinerGraph: {
      retrievedTables: ['public.orders', 'public.accounts', 'public.regions'],
      injectedBridge: 'public.addresses (auto-injected via pinned edge orders_to_shipping_address)',
      resolvedPaths: [
        {
          from: 'public.orders',
          to: 'public.accounts',
          on: 'orders.account_id = accounts.id',
          cardinality: 'N:1',
          weight: 0.2,
          source: 'log_mined',
        },
        {
          from: 'public.orders',
          to: 'public.addresses (shipping)',
          on: 'orders.shipping_address_id = shipping_address.id',
          cardinality: 'N:1',
          weight: 0.01,
          source: 'semantic_pin',
        },
        {
          from: 'public.addresses (shipping)',
          to: 'public.regions',
          on: 'shipping_address.region_id = regions.id',
          cardinality: 'N:1',
          weight: 0.01,
          source: 'semantic_pin',
        },
      ],
      solverTimeMs: 0.46,
    },
    tokens: {
      rawDdlTokens: 18420,
      prunedSchemaTokens: 740,
      unprunedSchemaTokens: 3420,
      systemAndFiscalTokens: 480,
      joinsAndMetricsTokens: 490,
      stateAndExamplesTokens: 340,
    },
    mSchemaPruned: `[DIALECT]: PostgreSQL 16 | [TODAY]: 2026-11-26 | [TZ]: Asia/Kolkata

[SCHEMA (PRUNED: 4 of 142 tables, 14 of 980 columns)]
# Table: public.orders (fact, est_rows: 1.24M)
  - order_id (BIGINT, PK) | account_id (FK) | shipping_address_id (FK)
  - amount (NUMERIC) | discount (NUMERIC) | status (enum: ['completed','pending','refunded']) | created_at (TIMESTAMPTZ)
# Table: public.accounts (dimension) -> id (PK), plan_tier (enum: ['FREE','SMB','ENT_PRO'])
# Table: public.addresses AS shipping_address (dimension) -> id (PK), region_id (FK)
# Table: public.regions (dimension) -> id (PK), state_code (enum: ['MH','KA','DL','TN','GJ'])

[PINNED & VERIFIED JOIN PATHS — USE EXACTLY THESE]
- public.orders.account_id = public.accounts.id (N:1, log_mined)
- public.orders.shipping_address_id = shipping_address.id (N:1, pinned: shipping_state)
- shipping_address.region_id = public.regions.id (N:1, pinned: shipping_state)

[EXPANDED COMPOSABLE SEMANTICS & FISCAL BOUNDS]
- Segment "completed_orders": orders.status = 'completed'
- Segment "enterprise_accounts": accounts.plan_tier = 'ENT_PRO'
- Metric "net_revenue": SUM(orders.amount - COALESCE(orders.discount, 0)) [segment: completed_orders]
- Composed Metric "aov": net_revenue / NULLIF(COUNT(orders.order_id), 0)
- Literal "Maharashtra" -> regions.state_code = 'MH'
- Fiscal Bound (FY2027 Q2): orders.created_at >= '2026-07-01 00:00:00+05:30' AND < '2026-10-01 00:00:00+05:30'`,
    mSchemaUnpruned: `[WARNING: COLUMN PRUNING DISABLED — 108 UNRELATED COLUMNS INJECTED]
# public.orders (38 cols: billing_address_id, shipping_address_id, fx_rate, utm_source, risk_score, ...)
# public.accounts (31 cols: crm_sf_id, billing_email [MASKED], credit_limit, nps_score, ...)
# public.addresses (19 cols: street_line_1, postal_code, geo_lat, geo_lon, ...)
# public.regions (20 cols: gst_zone, tax_slab_id, hub_warehouse_id, ...)
... Bloats prompt to 4,730+ tokens, exceeding compact floor ceiling and inviting billing vs shipping mistakes.`,
    modelThinking: `1. Composed metric aov expands deterministically from net_revenue / NULLIF(COUNT(o.order_id), 0).
2. Both net_revenue and completed_order_count inherit segment completed_orders (o.status = 'completed').
3. Semantic join pin explicitly locks shipping_address_id -> shipping_address -> regions (ignoring billing_address_id).
4. Grounded segment enterprise_accounts -> a.plan_tier = 'ENT_PRO'; literal Maharashtra -> r.state_code = 'MH'.
5. Apply pre-computed FY2027 Q2 Asia/Kolkata boundaries.`,
    generatedSqlMdl: `SELECT
  SUM(o.amount - COALESCE(o.discount, 0)) AS net_revenue,
  SUM(o.amount - COALESCE(o.discount, 0)) / NULLIF(COUNT(o.order_id), 0) AS aov
FROM public.orders AS o
JOIN public.accounts AS a
  ON o.account_id = a.id
JOIN public.addresses AS shipping_address
  ON o.shipping_address_id = shipping_address.id
JOIN public.regions AS r
  ON shipping_address.region_id = r.id
WHERE o.status = 'completed'
  AND a.plan_tier = 'ENT_PRO'
  AND r.state_code = 'MH'
  AND o.created_at >= TIMESTAMPTZ '2026-07-01 00:00:00+05:30'
  AND o.created_at < TIMESTAMPTZ '2026-10-01 00:00:00+05:30';`,
    generatedSqlCube: `-- Routed via Cube Core SQL API (Symmetric Aggregates + Pre-Aggregation)
SELECT
  MEASURE(net_revenue) AS net_revenue,
  MEASURE(aov) AS aov
FROM executive_orders_view
WHERE plan_tier = 'ENT_PRO'
  AND shipping_state_code = 'MH'
  AND created_at >= TIMESTAMPTZ '2026-07-01 00:00:00+05:30'
  AND created_at < TIMESTAMPTZ '2026-10-01 00:00:00+05:30';`,
    astChecks: [
      { check: '1. Read-Only AST Root', status: 'pass', detail: 'Root node is exp.Select; zero DML/DDL statements.' },
      { check: '2. Catalog & Column Existence', status: 'pass', detail: 'All 4 tables & 10 columns verified against Layer 3 catalog.' },
      { check: '3. PII Policy Gate', status: 'pass', detail: 'Zero deny/mask PII columns referenced.' },
      { check: '4. AST-Level Multi-Tenant RLS', status: 'rewritten', detail: 'Pooled-DB policy injected tenant_id = :tid onto all 4 joined base tables.' },
      { check: '5. Fan-Out / Chasm Trap Check', status: 'pass', detail: 'All 3 hops strictly N:1 from aggregated fact table orders.' },
      { check: '6. EXPLAIN Cost Dry-Run & Diagnostics', status: 'pass', detail: 'Total Cost 48,120 (< 500,000 cap); empty-result guard armed.' },
    ],
  },
  2: {
    turn: 2,
    userQuestion: 'Now break that down by week and switch to billing state instead',
    classification: 'Multi-Turn Refinement (Turn 2 — Swaps Semantic Join Pin via State Ledger)',
    stateLedgerJson: `{
  "turn_index": 2,
  "mode": "refinement_delta",
  "delta_ops": [
    "ADD_DIMENSION: DATE_TRUNC('week', orders.created_at AT TIME ZONE 'Asia/Kolkata')",
    "SWAP_JOIN_PIN: shipping_state -> billing_state (orders_to_billing_address)"
  ],
  "inherited_metrics": ["net_revenue", "aov"],
  "inherited_segments": ["completed_orders", "enterprise_accounts"],
  "inherited_filters": ["regions.state_code = 'MH'", "FY2027 Q2 (Asia/Kolkata)"],
  "chat_transcript_tokens_saved": 1520
}`,
    retrievalHits: [
      {
        channel: 'Conversation State Ledger (Redis)',
        latencyMs: 2,
        items: [
          'Loaded Turn 1 metrics [net_revenue, aov], segments, and FY2027 Q2 bounds (~240 tokens)',
          'Detected join-pin swap: shipping_state -> billing_state',
        ],
      },
      {
        channel: 'Composable Semantics (Dimension Pin Lookup)',
        latencyMs: 5,
        items: ['Dimension "billing_state" -> pins orders.billing_address_id = billing_address.id (wt 0.01)'],
      },
      {
        channel: 'Fiscal & Grain Resolver',
        latencyMs: 3,
        items: ['Week truncation rule (Monday start): DATE_TRUNC(\'week\', o.created_at AT TIME ZONE \'Asia/Kolkata\')'],
      },
      {
        channel: 'Semantic Result Cache Check',
        latencyMs: 2,
        items: ['Cache miss (new join pin billing_address + weekly grain) -> proceed to LLM Gateway'],
      },
    ],
    ambiguityCheck: {
      triggered: false,
      summary: 'Cleared Ambiguity Gate — Explicit Role Swap',
      note: 'User explicitly requested "billing state", cleanly swapping the pinned role edge from shipping_address_id to billing_address_id.',
    },
    steinerGraph: {
      retrievedTables: ['public.orders', 'public.accounts', 'public.regions'],
      injectedBridge: 'public.addresses (swapped to pinned edge orders_to_billing_address)',
      resolvedPaths: [
        {
          from: 'public.orders',
          to: 'public.accounts',
          on: 'orders.account_id = accounts.id',
          cardinality: 'N:1',
          weight: 0.2,
          source: 'log_mined',
        },
        {
          from: 'public.orders',
          to: 'public.addresses (billing)',
          on: 'orders.billing_address_id = billing_address.id',
          cardinality: 'N:1',
          weight: 0.01,
          source: 'semantic_pin',
        },
        {
          from: 'public.addresses (billing)',
          to: 'public.regions',
          on: 'billing_address.region_id = regions.id',
          cardinality: 'N:1',
          weight: 0.01,
          source: 'semantic_pin',
        },
      ],
      solverTimeMs: 0.19,
    },
    tokens: {
      rawDdlTokens: 18420,
      prunedSchemaTokens: 740,
      unprunedSchemaTokens: 3420,
      systemAndFiscalTokens: 480,
      joinsAndMetricsTokens: 490,
      stateAndExamplesTokens: 540,
    },
    mSchemaPruned: `[DIALECT]: PostgreSQL 16 | [TODAY]: 2026-11-26 | [TZ]: Asia/Kolkata

[SCHEMA (PRUNED: 4 of 142 tables, 14 of 980 columns — Prefix-Cache Aligned)]
# public.orders (fact) -> order_id (PK), account_id (FK), billing_address_id (FK), amount, discount, status, created_at
# public.accounts (dimension) -> id (PK), plan_tier
# public.addresses AS billing_address (dimension) -> id (PK), region_id (FK)
# public.regions (dimension) -> id (PK), state_code

[PINNED & VERIFIED JOIN PATHS]
- public.orders.account_id = public.accounts.id (N:1)
- public.orders.billing_address_id = billing_address.id (N:1, pinned: billing_state)
- billing_address.region_id = public.regions.id (N:1, pinned: billing_state)

[PRIOR QUERY STATE (Turn 1 -> Turn 2 Refinement Delta)]
- Preserve metrics (net_revenue, aov), segments (completed_orders, enterprise_accounts), MH & FY2027 Q2
- Swap join role: shipping_address -> billing_address
- Apply Week Grain Rule: DATE_TRUNC('week', o.created_at AT TIME ZONE 'Asia/Kolkata')`,
    mSchemaUnpruned: `[WARNING: PRUNING OFF + RAW MULTI-TURN TRANSCRIPT APPENDED]
- Full 4-table unpruned DDL (3,420 tokens)
- Raw Turn 1 prompt + reasoning trace + JSON payload (1,860 tokens)
... Total balloons to 6,290 tokens, overflowing compact model budget and diluting attention.`,
    modelThinking: `1. Refinement over Turn 1: preserve metrics net_revenue and aov plus segments and FY2027 Q2 filter.
2. Swap join path cleanly to pinned billing_address (orders.billing_address_id = billing_address.id).
3. Add Monday-start weekly bucket in Asia/Kolkata timezone and GROUP BY 1 ORDER BY 1 ASC.`,
    generatedSqlMdl: `SELECT
  DATE_TRUNC('week', o.created_at AT TIME ZONE 'Asia/Kolkata') AS week_start,
  SUM(o.amount - COALESCE(o.discount, 0)) AS net_revenue,
  SUM(o.amount - COALESCE(o.discount, 0)) / NULLIF(COUNT(o.order_id), 0) AS aov
FROM public.orders AS o
JOIN public.accounts AS a
  ON o.account_id = a.id
JOIN public.addresses AS billing_address
  ON o.billing_address_id = billing_address.id
JOIN public.regions AS r
  ON billing_address.region_id = r.id
WHERE o.status = 'completed'
  AND a.plan_tier = 'ENT_PRO'
  AND r.state_code = 'MH'
  AND o.created_at >= TIMESTAMPTZ '2026-07-01 00:00:00+05:30'
  AND o.created_at < TIMESTAMPTZ '2026-10-01 00:00:00+05:30'
GROUP BY 1
ORDER BY 1 ASC
LIMIT 1000;`,
    generatedSqlCube: `-- Routed via Cube Core SQL API (Pre-Aggregated Weekly Rollup Hit)
SELECT
  DATE_TRUNC('week', created_at) AS week_start,
  MEASURE(net_revenue) AS net_revenue,
  MEASURE(aov) AS aov
FROM executive_orders_view
WHERE plan_tier = 'ENT_PRO'
  AND billing_state_code = 'MH'
  AND created_at >= TIMESTAMPTZ '2026-07-01 00:00:00+05:30'
  AND created_at < TIMESTAMPTZ '2026-10-01 00:00:00+05:30'
GROUP BY 1
ORDER BY 1 ASC
LIMIT 1000;`,
    astChecks: [
      { check: '1. Read-Only AST Root', status: 'pass', detail: 'Root node is exp.Select; LIMIT 1000 verified.' },
      { check: '2. Catalog & Column Existence', status: 'pass', detail: 'Swapped billing_address_id & GROUP BY ordinal validated.' },
      { check: '3. PII Policy Gate', status: 'pass', detail: 'Zero restricted columns referenced.' },
      { check: '4. AST-Level Multi-Tenant RLS', status: 'rewritten', detail: 'Tenant predicates injected onto all 4 joined base tables.' },
      { check: '5. Fan-Out / Chasm Trap Check', status: 'pass', detail: 'Strict N:1 joins from orders; zero row multiplication.' },
      { check: '6. EXPLAIN Cost & Semantic Cache Write', status: 'pass', detail: 'Cost 51,240; result cached in Redis for <50ms repeat hits.' },
    ],
  },
};

export interface CritiqueRow {
  dimension: string;
  previousDraft: string;
  gapIdentified: string;
  upgradedDesign: string;
  docId: string;
  docLabel: string;
  sectionHint: string;
}

export const CRITIQUE_ROWS: CritiqueRow[] = [
  {
    dimension: 'Model-Agnostic Runtime',
    previousDraft: 'Hardcoded prompt budgets, thinking tags, and serving flags specifically for Gemma 4 26B.',
    gapIdentified: 'Switching to Qwen3, Llama, Gemini, Claude, or OpenAI breaks reasoning parsing, JSON decoding, and context sizing.',
    upgradedDesign: 'ModelProfileResolver automatically infers token budget, reasoning protocol, structured output mode, caching, and retries for any configured LLM (with Gemma 4 26B as the compact floor baseline).',
    docId: 'architecture',
    docLabel: '01-ARCHITECTURE.md',
    sectionHint: 'Section 3: Model-Agnostic LLM Runtime',
  },
  {
    dimension: 'Configurable Embeddings & Reranker',
    previousDraft: 'Mentioned pgvector without specifying embedding provider abstraction or vector dimension migrations.',
    gapIdentified: 'Hardcoding vector(768) breaks migrations when upgrading embedding models; raw DDL text retrieves noisy schemas.',
    upgradedDesign: 'Pluggable EmbeddingProvider (bge-m3, nomic, Qwen3-Embedding, gemini-embedding-001) + dimension-safe partial halfvec HNSW indexes + zero-downtime shadow re-indexing + optional cross-encoder reranker.',
    docId: 'semantic-context',
    docLabel: '03-SEMANTIC-AND-CONTEXT.md',
    sectionHint: 'Section 2: Configurable Embedding Model',
  },
  {
    dimension: 'Composable Business Semantics',
    previousDraft: 'Flat YAML metrics and simple text glossary replacements detached from join paths.',
    gapIdentified: 'Duplicate WHERE filters drift across metrics, plain synonyms cannot pin billing vs. shipping joins, and analysts dislike editing raw YAML.',
    upgradedDesign: 'Reusable entities, named segments, composed metrics, explicit column_refs & join_pins, 3 easy authoring workflows (Visual Builder / NL Draft / Save-from-Chat), and automated schema-drift impact checks.',
    docId: 'semantic-context',
    docLabel: '03-SEMANTIC-AND-CONTEXT.md',
    sectionHint: 'Section 1: Composable Business Semantics',
  },
  {
    dimension: 'Pre-LLM Ambiguity Gate',
    previousDraft: 'Always proceeded directly to SQL generation on every user turn.',
    gapIdentified: 'Silent wrong guesses when two metrics collide (gross vs. net revenue) or a role-playing join (billing vs. shipping) is unpinned.',
    upgradedDesign: 'Deterministic Ambiguity Gate intercepts colliding metrics, unpinned role-playing joins, or multi-match entity literals and prompts a 1-click user clarification before calling the LLM.',
    docId: 'semantic-context',
    docLabel: '03-SEMANTIC-AND-CONTEXT.md',
    sectionHint: 'Section 3: Pre-LLM Deterministic Ambiguity Gate',
  },
  {
    dimension: 'Hybrid Semantic Serving',
    previousDraft: 'Offered a split choice between Wren-style YAML MDL vs. Cube Core.',
    gapIdentified: 'Creates a painful migration cliff when DDL-first tenants grow into multi-fact enterprise workloads.',
    upgradedDesign: 'Hybrid Meridian MDL Core (universal YAML/JSON + sqlglot) with an optional deterministic MDL-to-Cube Core compiler adapter.',
    docId: 'architecture',
    docLabel: '01-ARCHITECTURE.md',
    sectionHint: 'Section 5: Hybrid Semantic Architecture',
  },
  {
    dimension: 'Incremental Schema Drift Sync',
    previousDraft: 'Assumed full database re-profiling on every schema sync.',
    gapIdentified: 'Wastes warehouse compute and silently breaks Layer 2 metrics when upstream columns are renamed or dropped.',
    upgradedDesign: 'SHA-256 catalog fingerprinting profiles only changed tables and flags broken Layer 2 metrics/segments as needs_review_drift.',
    docId: 'deterministic-engine',
    docLabel: '02-DETERMINISTIC-ENGINE.md',
    sectionHint: 'Section 1: Dual Schema Ingestion & Incremental Schema Drift Sync',
  },
  {
    dimension: 'Composite & Polymorphic Keys',
    previousDraft: 'Focused on single-column PK/FK heuristics and basic M:N bridges.',
    gapIdentified: 'Misses ERP composite keys (org_id, invoice_no), SaaS polymorphic edges (entity_type + entity_id), and role-playing dimensions.',
    upgradedDesign: 'Arity-blocked composite PK/FK discovery, predicated polymorphic edge typing, role-playing alias disambiguation, and anti-triviality guards.',
    docId: 'deterministic-engine',
    docLabel: '02-DETERMINISTIC-ENGINE.md',
    sectionHint: 'Section 2: Upgraded 4-Stage Deterministic PK/FK Engine',
  },
  {
    dimension: 'Multi-Turn Conversations & Caching',
    previousDraft: 'Modeled single-turn generation with no semantic query cache.',
    gapIdentified: 'Raw chat history dilutes compact models; repeated dashboard queries waste LLM latency and warehouse scan credits.',
    upgradedDesign: 'Redis Conversation State Ledger (~250 tokens) for follow-up AST/join-pin patching + normalized Semantic/AST Query Cache (<50ms repeat hits).',
    docId: 'semantic-context',
    docLabel: '03-SEMANTIC-AND-CONTEXT.md',
    sectionHint: 'Section 4: Fiscal Calendar & Multi-Turn Conversation State Ledger',
  },
  {
    dimension: 'Tenant Security, PII & Cost Caps',
    previousDraft: 'Noted read-only DB credentials, LIMIT 1000, and pooled AST RLS.',
    gapIdentified: 'Omitted KMS secret vaulting, dual isolated/pooled DB policies, PII column masking, and warehouse bytes-scanned caps.',
    upgradedDesign: 'Zero-trust KMS envelope encryption, dual-mode RLS, sqlglot PII deny/mask rewriting, dialect pre-flight cost dry-runs, and empty-result diagnostics.',
    docId: 'architecture',
    docLabel: '01-ARCHITECTURE.md',
    sectionHint: 'Section 6: Multi-Tenant Security, Credential Vaulting & Cost Governance',
  },
  {
    dimension: 'Cross-Model Eval & SLO Gates',
    previousDraft: 'Mentioned Golden SQL storage for few-shot retrieval only.',
    gapIdentified: 'No automated harness to validate accuracy across swapped LLM or embedding models before deployment.',
    upgradedDesign: '3-Tier Cross-Model Evaluation Harness verifying PK/FK F1, retrieval recall, execution accuracy, ambiguity precision, and fan-out safety across both floor and frontier models.',
    docId: 'implementation-plan',
    docLabel: '04-IMPLEMENTATION-PLAN.md',
    sectionHint: 'Section 5: Three-Tier Cross-Model Evaluation Harness',
  },
];
