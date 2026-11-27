# 02. Dual Schema Ingestion, Drift Diffing, Deterministic PK/FK Engine & Join Graph

## 1. Dual Schema Ingestion & Incremental Schema Drift Sync

Both Live DB connections and raw DDL uploads compile into the identical **Canonical Schema Intermediate Representation (IR)** so every downstream component is source-agnostic.

### 1.1 Path A: Raw DDL Ingestion (`sqlglot`)
- Parses multi-statement `.sql` scripts across 20+ dialects (`postgres`, `snowflake`, `bigquery`, `mysql`, `clickhouse`, `tsql`, `duckdb`, `oracle`) via `sqlglot.parse(ddl, read=dialect)`.
- Extracts tables, normalized type families (`INT`, `FLOAT`, `DECIMAL`, `STRING`, `UUID`, `DATE`, `TIMESTAMP`, `BOOL`, `JSON`), nullability, identity/auto-increment tokens, comments, and explicit constraints.
- Sets `source_mode: "ddl_only"` so the PK/FK scorer automatically re-normalizes confidence weights without live sampling.

### 1.2 Path B: Live DB Catalog + Incremental Drift Diffing + Budgeted Profiler
Re-profiling 500 tables on every sync wastes warehouse credits and risks stale metadata. Meridian BI uses **Incremental Schema Diffing**:
1. **Catalog Fingerprint Pass (< 2s):** Queries read-only system catalogs (`information_schema`, `pg_class`, `TABLE_STORAGE`) and computes a deterministic SHA-256 fingerprint per table over `(column_names, raw_types, nullability, explicit_constraints, row_count_bucket)`.
2. **Delta-Only Profiling:** Only **new or structurally modified tables** (plus tables whose row count shifted by `> 25%` or whose profile is older than 7 days) run the budgeted `TABLESAMPLE` profiler (`<= 3s` timeout, `<= 50,000` sampled rows; never full `COUNT(*)`).
3. **Categorical Enum & PII Signal Capture:** Captures top 50 distinct values + frequencies for columns with `approx_ndv <= 50` into `enum_value_index` (`pg_trgm`), and flags regex/distribution PII candidates (email, SSN, phone, IBAN) for Layer 2 review.
4. **Query Log AST Mining (Optional High-Signal Shortcut):** Parses up to 5,000 recent analytical `SELECT` queries (`pg_stat_statements`, Snowflake `ACCOUNT_USAGE.QUERY_HISTORY`, BigQuery `INFORMATION_SCHEMA.JOBS`) with `sqlglot` to mine production `JOIN ... ON` edges AND frequent aggregation expressions (`SUM(amount - discount)`) to auto-suggest Layer 2 metrics!
5. **Downstream Drift Impact Report:** Before promoting a new Layer 1 snapshot, the diff engine checks every `column_ref` and `join_pin` in Layer 2 Business Semantics. If a referenced column was renamed or dropped, the impacted semantic concept is marked `status = "needs_review_drift"` with an explicit rename suggestion instead of breaking silently at query time.

---

## 2. The Upgraded 4-Stage Deterministic PK/FK Inference Engine

Brute-force column pair comparison is $O(C^2)$ and fails at enterprise scale. Meridian BI runs a deterministic **4-stage funnel** supporting **single keys, composite keys, role-playing dimensions, and polymorphic associations**.

### Stage 1: Primary Key (Single & Composite) Candidate Detection
1. **Single-Column PK Scoring (`[0.0, 1.0]`):**
   - Explicit PK / Unique Not-Null Index: `1.00`.
   - Live DB statistical uniqueness: eligible only for `INT`, `UUID`, or short `STRING` (`avg_len <= 64`). If `null_ratio == 0.0` AND `approx_ndv / est_rows >= 0.99` (sample-verified): `+0.65`.
   - Lexical/structural tokens (`id`, `<table_singular>_id`, `pk_*`, `*_uuid`, `*_code` + `NOT NULL` / `IDENTITY`): `+0.30`.
2. **Composite PK Detection (2-Column & 3-Column):**
   - Triggered when no single column scores `>= 0.85` (common in ERP line items, multi-tenant tables, and M:N bridge tables).
   - Selects `NOT NULL` key-like columns (`*_id`, `*_no`, `*_code`, `line_num`, `tenant_id`), tests combinations ordered by descending NDV product, and verifies `COUNT(DISTINCT (col_a, col_b)) / COUNT(*) >= 0.995` on the sample (or composite `UNIQUE` indexes in DDL-only mode).

### Stage 2: Fast Candidate Blocking & Query-Log Mining ($O(C^2) \rightarrow O(C)$)
1. **Query-Log AST Mining:** Extracts normalized `ON a.c1 = b.c1 [AND a.c2 = b.c2]` pairs and ranks by frequency and distinct user count. Recovers 80–90% of implicit joins with >98% precision.
2. **Strict Type-Family & Arity Blocking:** Single FK matches only single PK of the same `type_family`; composite FK of arity $k$ matches only composite PK of arity $k$ with pairwise type compatibility.
3. **Lexical Normalization, Abbreviation Dictionary & Role-Playing Detection:**
   - Lemmatizes `snake_case`/`camelCase` and expands deterministic business abbreviations (`cust -> customer`, `acct -> account`, `org -> organization`, `usr -> user`, `inv -> invoice`, `prod -> product`, `addr -> address`, `dept -> department`).
   - **Role-Playing Prefix Stripping:** Strips semantic prefixes (`billing_`, `shipping_`, `primary_`, `created_by_`, `owner_`, `parent_`, `origin_`, `destination_`). Example: `orders.billing_address_id` and `orders.shipping_address_id` both bind to `addresses.id` as **two distinct named join edges** with `role_alias: "billing_address"` and `role_alias: "shipping_address"`.
4. **Polymorphic Association Detection (`<stem>_type` + `<stem>_id`):**
   - Detects co-occurring column pairs (`entity_type` + `entity_id`, `commentable_type` + `commentable_id`).
   - Maps distinct `<stem>_type` values (`'Order'`, `'Invoice'`, `'Ticket'`) to target tables and emits **predicated polymorphic edges** carrying mandatory `predicate_clause` filters (`audit_logs.entity_type = 'Order'`).

### Stage 3: Fast Value-Inclusion Dependency (IND) & Cardinality Verification (Live DB Only)
1. **$O(1)$ Min/Max Containment Rejection:** Immediately discards numeric/date pairs where `fk.min < pk.min` or `fk.max > pk.max`.
2. **Stratified Reservoir Sample + Bloom/Indexed Batch Check:**
   - Draws $S = 1,000$ distinct non-null values/tuples from `T_src.fk_cols` (pre-filtered by `predicate_clause` for polymorphic edges).
   - Checks membership against `T_dst.pk_cols` via indexed `WHERE pk IN (...)` batching (`< 150ms`) or an in-memory **Bloom Filter / Theta Sketch** built during Stage 1.
   - Computes $\text{IND} = \frac{|S \cap PK|}{|S|}$; requires `IND >= 0.95` for confirmation.
   - **Anti-Triviality Guard:** Rejects small-integer coincidences (e.g., `orders.quantity` matching `countries.id` over `1..10`) whenever `max <= 50` and lexical affinity is `< 0.30`.
3. **Cardinality & Bridge Classification:**
   - `1:1` (`fk` unique), `N:1` (`fk` non-unique, `pk` unique), and **`M:N Bridge Table`** (2+ outgoing `N:1` FKs forming a composite PK with `<= 3` non-key payload columns).

### Stage 4: Weighted Confidence Scoring & Governance
- **Live DB Mode:**
  $$S_{\text{live}} = 0.40 \cdot \text{ExplicitOrLog} + 0.30 \cdot \text{INDScore} + 0.20 \cdot \text{LexicalAffinity} + 0.10 \cdot \text{TypeExactness}$$
- **DDL-Only Mode (Re-Normalized):**
  $$S_{\text{ddl}} = 0.45 \cdot \text{ExplicitOrIndex} + 0.40 \cdot \text{LexicalAffinity} + 0.15 \cdot \text{TypeExactness}$$

| Confidence Band | Governance State | Runtime Effect |
| :--- | :--- | :--- |
| **`>= 0.90`** | **Auto-Active** | Compiled directly into the tenant's `rustworkx` Join Graph. |
| **`0.65 – 0.89`** | **Pending Review** | Surfaced in the Tenant Modeling UI for 1-click approval; excluded until confirmed. |
| **`< 0.65`** | **Rejected** | Ignored unless manually added in Layer 2. |

---

## 3. Optimized Relationship Storage & Pinned `rustworkx` Join-Path Engine

### 3.1 Graph Structure & Edge Weights
Each tenant's compiled Layer 3 builds a lightweight `rustworkx.PyDiGraph` serialized with MsgPack into Redis (`t:{tenant_id}:graph:v{version}`) and LRU-cached in worker memory:

- **Nodes:** `fqn`, `role_hint` (`fact | dimension | bridge`), `est_rows_bucket`, `pk_columns`, `rls_column`.
- **Edges:** `edge_id`, `src_table`, `dst_table`, `join_pairs` (supports composite keys), `predicate_clause` (polymorphic), `role_alias` (role-playing), `cardinality`, `source`, `weight`.

| Edge Characteristic | Base Weight | Rationale |
| :--- | :---: | :--- |
| Semantic `join_pin` (explicitly bound by matched metric/dimension) | **`0.01`** | Forces the exact business-approved join path (e.g., `shipping_address`) |
| Layer 2 Manual Override / Explicit FK | `0.10` | Ground-truth schema constraint |
| Query-Log Mined Join (`freq >= 10`) | `0.20` | Proven production join |
| Auto-Inferred High-Confidence (`>= 0.90`) | `0.50` | Strong statistical + lexical evidence |
| Polymorphic Discriminated Edge | `0.80` | Valid, secondary to direct FKs |
| Bridge Table Hop (`M:N`) | `+0.60` | Traversed only when needed |
| Fact-to-Fact / `1:N -> N:1` Fan-Out Hop | `2.50` | Heavily penalized to prevent chasm traps |

### 3.2 Pinned Weighted Steiner Tree Resolution (< 1 ms)
Given target tables $T$ plus any `join_pins` inherited from matched Layer 2 Business Semantics:
1. Lock all pinned edges (weight `0.01`) into the active subgraph so role-playing ambiguity (e.g., *"Revenue by Shipping State"* vs *"Revenue by Billing State"*) is resolved deterministically before pathfinding.
2. Compute pairwise Dijkstra shortest paths on the undirected projection (`< 0.3 ms` for 1,000 nodes) and construct the **Minimum Spanning Tree (Kou–Markowsky–Berman 2-approximation Steiner Tree)**.
3. Auto-inject required intermediate/bridge tables, deduplicate joins, and detect **chasm traps** (two `N:1` fact tables converging on one dimension):
   - In `mdl_sqlglot` mode: emits an explicit `[FAN-OUT GUARD]` directive requiring pre-aggregated CTEs per fact table (verified statically by `sqlglot`).
   - In `cube_adapter` mode: routes to the compiled Cube View for automatic symmetric aggregates.
