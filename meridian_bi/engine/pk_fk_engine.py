"""4-Stage Deterministic PK/FK Inference Engine.

Solves implicit schema relationships without LLM guessing:
  Stage 1: Single & Composite (2–3 col) Primary Key detection
  Stage 2: Fast O(N) blocking via Query-Log AST Mining, Type/Arity compatibility,
           Lexical/Abbreviation normalization, Role-Playing prefix stripping,
           and Polymorphic (<stem>_type + <stem>_id) association discovery
  Stage 3: O(1) Min/Max range rejection, Reservoir Sample + Bloom Filter IND
           verification, Anti-Triviality guard, and Cardinality / M:N Bridge tagging
  Stage 4: Calibrated Live-DB & DDL-only confidence scoring, governance bucketing,
           and deterministic join-graph edge weighting
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import math
import re
from typing import Any, Optional, Protocol

from .ddl_parser import MinedJoinObservation
from .schema_ir import (
    CanonicalSchemaIR,
    ColumnIR,
    EdgeSource,
    GovernanceStatus,
    JoinEdge,
    TableIR,
    TypeFamily,
)

# ---------------------------------------------------------------------------
# Lexical normalization, lemmatization & deterministic domain dictionaries
# ---------------------------------------------------------------------------

ABBREVIATION_MAP: dict[str, str] = {
    "cust": "customer",
    "acct": "account",
    "org": "organization",
    "usr": "user",
    "inv": "invoice",
    "prod": "product",
    "addr": "address",
    "dept": "department",
    "emp": "employee",
    "cat": "category",
    "qty": "quantity",
    "ws": "workspace",
    "cc": "cost_center",
    "gl": "general_ledger",
    "txn": "transaction",
    "ord": "order",
    "reg": "region",
    "loc": "location",
    "mgr": "manager",
    "ref": "reference",
}

ROLE_PLAYING_PREFIXES: tuple[str, ...] = (
    "billing_",
    "shipping_",
    "delivery_",
    "primary_",
    "secondary_",
    "created_by_",
    "updated_by_",
    "approved_by_",
    "assigned_to_",
    "owner_",
    "parent_",
    "original_",
    "origin_",
    "destination_",
    "source_",
    "target_",
    "sender_",
    "receiver_",
    "manager_",
)

PK_ELIGIBLE_FAMILIES: set[TypeFamily] = {
    TypeFamily.INT,
    TypeFamily.UUID,
    TypeFamily.STRING,
}

COMPOSITE_PK_ELIGIBLE_FAMILIES: set[TypeFamily] = {
    TypeFamily.INT,
    TypeFamily.UUID,
    TypeFamily.STRING,
    TypeFamily.DATE,
}

KEY_SUFFIXES: tuple[str, ...] = ("_id", "_uuid", "_key", "_code", "_no", "_num", "_pk")


def split_identifier_tokens(name: str) -> list[str]:
    """Split snake_case and camelCase identifiers into normalized lowercase tokens."""
    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    raw_tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", step1) if t]
    expanded: list[str] = []
    for tok in raw_tokens:
        mapped = ABBREVIATION_MAP.get(tok, tok)
        expanded.extend(mapped.split("_"))
    return expanded


def singularize_token(token: str) -> str:
    t = token.lower()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith(("ses", "xes", "zes", "ches", "shes")):
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def normalize_entity_stem(name: str) -> str:
    tokens = [singularize_token(tok) for tok in split_identifier_tokens(name)]
    return "_".join(tokens)


def strip_role_prefix(col_name: str) -> tuple[Optional[str], str]:
    """Return (role_prefix, remainder) if column starts with a known role-playing prefix."""
    lower = col_name.lower()
    for prefix in ROLE_PLAYING_PREFIXES:
        if lower.startswith(prefix) and len(lower) > len(prefix) + 1:
            return prefix.rstrip("_"), lower[len(prefix) :]
    return None, lower


def strip_key_suffix(col_name: str) -> str:
    lower = col_name.lower()
    for suffix in KEY_SUFFIXES:
        if lower.endswith(suffix) and len(lower) > len(suffix):
            return lower[: -len(suffix)]
    return lower


def lexical_fk_affinity(
    src_col: str, dst_table: TableIR, dst_pk_col: str
) -> tuple[float, Optional[str]]:
    """Compute deterministic lexical affinity in [0.0, 1.0] plus optional role_alias."""
    dst_stem = normalize_entity_stem(dst_table.short_name)
    dst_pk_lower = dst_pk_col.lower()
    src_lower = src_col.lower()

    role_prefix, remainder = strip_role_prefix(src_lower)
    rem_stem = normalize_entity_stem(strip_key_suffix(remainder))
    full_stem = normalize_entity_stem(strip_key_suffix(src_lower))

    role_alias: Optional[str] = None
    if role_prefix:
        role_alias = f"{role_prefix}_{dst_stem}"

    # 1. Exact <table_singular>_id / <table_singular>_uuid / <table_singular>_code match
    if full_stem == dst_stem and src_lower.endswith(KEY_SUFFIXES):
        return 0.96, None

    # 2. Role-playing match: billing_address_id -> addresses.id
    if role_prefix and rem_stem == dst_stem and remainder.endswith(KEY_SUFFIXES):
        return 0.90, role_alias

    # 3. Same explicit non-generic key name across tables: orders.account_id <-> accounts.account_id
    if src_lower == dst_pk_lower and src_lower not in ("id", "uuid", "code", "key"):
        return 0.98, None

    # 4. Role-playing + matching destination PK name: refunds.original_order_id -> orders.order_id
    if role_prefix and remainder == dst_pk_lower:
        return 0.88, role_alias

    # 5. Abbreviation-normalized stem overlap (e.g. ws_uuid -> workspaces.uuid)
    src_tokens = set(singularize_token(t) for t in split_identifier_tokens(strip_key_suffix(remainder)))
    dst_tokens = set(singularize_token(t) for t in split_identifier_tokens(dst_table.short_name))
    if src_tokens and dst_tokens:
        jaccard = len(src_tokens & dst_tokens) / len(src_tokens | dst_tokens)
        if jaccard >= 0.5 and remainder.endswith(KEY_SUFFIXES):
            return round(0.70 + 0.22 * jaccard, 3), role_alias if role_prefix else None

    return 0.0, None


# ---------------------------------------------------------------------------
# Deterministic Bloom Filter for fast O(1) Inclusion Dependency (IND) tests
# ---------------------------------------------------------------------------


class BloomFilter:
    """Memory-efficient Bloom Filter using SHA-256 double hashing."""

    def __init__(self, expected_items: int, false_positive_rate: float = 0.01):
        n = max(16, expected_items)
        p = min(max(false_positive_rate, 1e-6), 0.25)
        self.bit_size = max(64, int(-(n * math.log(p)) / (math.log(2) ** 2)))
        self.hash_count = max(2, min(12, int((self.bit_size / n) * math.log(2))))
        self._bits = bytearray((self.bit_size + 7) // 8)
        self.count = 0

    def _hashes(self, item: Any) -> tuple[int, int]:
        raw = str(item).encode("utf-8")
        digest = hashlib.sha256(raw).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1  # Ensure odd step
        return h1, h2

    def add(self, item: Any) -> None:
        h1, h2 = self._hashes(item)
        for i in range(self.hash_count):
            pos = (h1 + i * h2) % self.bit_size
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self.count += 1

    def __contains__(self, item: Any) -> bool:
        h1, h2 = self._hashes(item)
        for i in range(self.hash_count):
            pos = (h1 + i * h2) % self.bit_size
            if not (self._bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def inclusion_ratio(self, samples: list[Any]) -> float:
        non_null = [s for s in samples if s is not None]
        if not non_null:
            return 0.0
        hits = sum(1 for s in non_null if s in self)
        return hits / len(non_null)


# ---------------------------------------------------------------------------
# Sample Provider Protocol (pluggable live DB sampler or in-memory test fixture)
# ---------------------------------------------------------------------------


class LiveSampleProvider(Protocol):
    """Supplies stratified distinct non-null column/tuple samples for Stage 3 IND testing."""

    def get_column_sample(
        self,
        table_fqn: str,
        columns: tuple[str, ...],
        predicate: Optional[tuple[str, str]] = None,
        limit: int = 1000,
    ) -> list[Any]:
        ...

    def get_pk_bloom_or_set(
        self, table_fqn: str, pk_columns: tuple[str, ...]
    ) -> Optional[BloomFilter]:
        ...


# ---------------------------------------------------------------------------
# Configuration & Output Models
# ---------------------------------------------------------------------------


@dataclass
class InferenceConfig:
    auto_active_threshold: float = 0.90
    pending_review_threshold: float = 0.65
    ind_strong_threshold: float = 0.95
    anti_triviality_max_int: int = 50
    anti_triviality_min_lexical: float = 0.30
    pk_confidence_threshold: float = 0.85


@dataclass
class PKFKInferenceResult:
    inferred_pks: dict[str, list[str]]
    bridge_tables: list[str]
    edges: list[JoinEdge]

    @property
    def active_edges(self) -> list[JoinEdge]:
        return [e for e in self.edges if e.status == "active"]

    @property
    def pending_edges(self) -> list[JoinEdge]:
        return [e for e in self.edges if e.status == "pending_review"]


# ---------------------------------------------------------------------------
# Main 4-Stage Deterministic PK/FK Inference Engine
# ---------------------------------------------------------------------------


class PKFKInferenceEngine:
    """Runs the 4-stage PK/FK inference funnel on a CanonicalSchemaIR."""

    def __init__(self, config: Optional[InferenceConfig] = None):
        self.config = config or InferenceConfig()

    def infer(
        self,
        schema_ir: CanonicalSchemaIR,
        mined_joins: Optional[list[MinedJoinObservation]] = None,
        sample_provider: Optional[LiveSampleProvider] = None,
        manual_edges: Optional[list[JoinEdge]] = None,
        disabled_edge_signatures: Optional[set[str]] = None,
    ) -> PKFKInferenceResult:
        mined_joins = mined_joins or []
        disabled = {s.lower() for s in (disabled_edge_signatures or set())}

        # Stage 1: Detect Single & Composite Primary Keys
        inferred_pks: dict[str, list[str]] = {}
        for table in schema_ir.tables:
            pk_cols = self._detect_primary_key(table, schema_ir.source_mode, sample_provider)
            table.inferred_pk_columns = pk_cols
            inferred_pks[table.fqn] = pk_cols

        # Build lookup maps for Stage 2 blocking
        mined_index = self._index_mined_joins(mined_joins)
        bloom_cache: dict[tuple[str, tuple[str, ...]], Optional[BloomFilter]] = {}

        def get_bloom(tbl: TableIR, pk_cols: tuple[str, ...]) -> Optional[BloomFilter]:
            cache_key = (tbl.fqn, pk_cols)
            if cache_key in bloom_cache:
                return bloom_cache[cache_key]
            bf: Optional[BloomFilter] = None
            if sample_provider is not None:
                bf = sample_provider.get_pk_bloom_or_set(tbl.fqn, pk_cols)
            elif len(pk_cols) == 1:
                col = tbl.get_column(pk_cols[0])
                if col and col.stats and col.stats.sample_values:
                    bf = BloomFilter(max(len(col.stats.sample_values), 64))
                    for v in col.stats.sample_values:
                        if v is not None:
                            bf.add(v)
            bloom_cache[cache_key] = bf
            return bf

        candidate_edges: dict[str, JoinEdge] = {}

        # Stage 2A: Explicit Foreign Key Constraints (Confidence = 1.00, Weight = 0.10)
        for src_table in schema_ir.tables:
            for con in src_table.constraints:
                if con.kind != "foreign_key" or not con.ref_table or not con.ref_columns:
                    continue
                dst_table = schema_ir.get_table(con.ref_table)
                if not dst_table or dst_table.fqn == src_table.fqn:
                    continue
                pairs = list(zip(con.columns, con.ref_columns))
                edge = self._build_edge(
                    src_table=src_table,
                    dst_table=dst_table,
                    join_pairs=pairs,
                    source="explicit",
                    explicit_or_log=1.0,
                    ind_score=1.0 if schema_ir.source_mode == "live_db" else None,
                    lexical=1.0,
                    type_exact=1.0,
                    role_alias=None,
                    predicate_clause=None,
                    is_live=(schema_ir.source_mode == "live_db"),
                    explanation="Explicit FOREIGN KEY constraint from schema catalog/DDL.",
                )
                self._register_edge(candidate_edges, edge, disabled)

        # Stage 2B: Query-Log Mined Joins (Highest-Signal Implicit Shortcut)
        for obs in mined_joins:
            src_t = schema_ir.get_table(obs.src_table)
            dst_t = schema_ir.get_table(obs.dst_table)
            if not src_t or not dst_t or src_t.fqn == dst_t.fqn:
                continue
            # Orient edge so destination is the PK table when possible
            oriented = self._orient_join(src_t, dst_t, obs.join_pairs, inferred_pks)
            s_tbl, d_tbl, pairs = oriented

            if not self._type_families_compatible(s_tbl, d_tbl, pairs):
                continue

            ind_score = self._compute_ind_score(
                s_tbl, d_tbl, pairs, obs.predicate_clause, schema_ir.source_mode, sample_provider, get_bloom
            )
            if ind_score is not None and ind_score < 0.80:
                continue

            log_strength = min(1.0, 0.72 + 0.08 * math.log2(obs.frequency + 1))
            lex_score, role_alias = self._pair_lexical_score(s_tbl, d_tbl, pairs)
            type_exact = self._type_exactness(s_tbl, d_tbl, pairs)

            edge = self._build_edge(
                src_table=s_tbl,
                dst_table=d_tbl,
                join_pairs=pairs,
                source="polymorphic" if obs.predicate_clause else "log_mined",
                explicit_or_log=log_strength,
                ind_score=ind_score,
                lexical=max(lex_score, 0.70),
                type_exact=type_exact,
                role_alias=role_alias,
                predicate_clause=obs.predicate_clause,
                is_live=(schema_ir.source_mode == "live_db"),
                explanation=(
                    f"Mined in {obs.frequency} historical queries across {len(obs.distinct_users)} user(s)."
                ),
            )
            self._register_edge(candidate_edges, edge, disabled)

        # Stage 2C: Single-Column & Role-Playing Lexical + Type Blocking
        for src_table in schema_ir.tables:
            for src_col in src_table.columns:
                if src_col.type_family not in PK_ELIGIBLE_FAMILIES:
                    continue
                for dst_table in schema_ir.tables:
                    if dst_table.fqn == src_table.fqn:
                        continue
                    dst_pks = inferred_pks.get(dst_table.fqn, [])
                    if len(dst_pks) != 1:
                        continue
                    dst_pk_col = dst_table.get_column(dst_pks[0])
                    if not dst_pk_col or dst_pk_col.type_family != src_col.type_family:
                        continue

                    lex_score, role_alias = lexical_fk_affinity(src_col.name, dst_table, dst_pk_col.name)
                    log_sig = mined_index.get((src_table.fqn, dst_table.fqn, ((src_col.name.lower(), dst_pk_col.name.lower()),)), 0.0)

                    # Fast blocking: require either lexical signal, log signal, or live sample evidence
                    if lex_score < 0.30 and log_sig == 0.0:
                        # Still test live IND ONLY if column looks like a key AND passes anti-triviality
                        if schema_ir.source_mode != "live_db" or not src_col.name.lower().endswith(KEY_SUFFIXES):
                            continue

                    # Stage 3: Range containment + Bloom/Sample IND + Anti-Triviality Guard
                    if schema_ir.source_mode == "live_db":
                        if not self._range_contained(src_col, dst_pk_col):
                            continue
                        if self._fails_anti_triviality(src_col, lex_score):
                            continue
                        ind_score = self._compute_ind_score(
                            src_table,
                            dst_table,
                            [(src_col.name, dst_pk_col.name)],
                            None,
                            schema_ir.source_mode,
                            sample_provider,
                            get_bloom,
                        )
                        if ind_score is not None and ind_score < 0.70 and log_sig == 0.0:
                            continue
                    else:
                        ind_score = None

                    # Structural boost in DDL-only mode if column is NOT NULL & exact key suffix match
                    ddl_struct = 0.75 if (schema_ir.source_mode == "ddl_only" and not src_col.nullable and lex_score >= 0.90) else 0.0
                    explicit_or_log = max(log_sig, ddl_struct)
                    type_exact = self._type_exactness(src_table, dst_table, [(src_col.name, dst_pk_col.name)])

                    edge = self._build_edge(
                        src_table=src_table,
                        dst_table=dst_table,
                        join_pairs=[(src_col.name, dst_pk_col.name)],
                        source="log_mined" if log_sig > 0 else "inferred",
                        explicit_or_log=explicit_or_log,
                        ind_score=ind_score,
                        lexical=lex_score,
                        type_exact=type_exact,
                        role_alias=role_alias,
                        predicate_clause=None,
                        is_live=(schema_ir.source_mode == "live_db"),
                        explanation=self._explain_inferred(src_col.name, dst_table.short_name, lex_score, ind_score, role_alias),
                    )
                    self._register_edge(candidate_edges, edge, disabled)

        # Stage 2D: Composite Foreign Key Detection (Arity-Blocked k=2, 3)
        for dst_table in schema_ir.tables:
            dst_pks = inferred_pks.get(dst_table.fqn, [])
            if len(dst_pks) < 2:
                continue
            dst_pk_objs = [dst_table.get_column(c) for c in dst_pks]
            if any(c is None for c in dst_pk_objs):
                continue

            for src_table in schema_ir.tables:
                if src_table.fqn == dst_table.fqn:
                    continue
                matched_pairs: list[tuple[str, str]] = []
                for pk_obj in dst_pk_objs:
                    assert pk_obj is not None
                    src_match = src_table.get_column(pk_obj.name)
                    if src_match and src_match.type_family == pk_obj.type_family:
                        matched_pairs.append((src_match.name, pk_obj.name))

                if len(matched_pairs) != len(dst_pks):
                    continue

                ind_score = self._compute_ind_score(
                    src_table,
                    dst_table,
                    matched_pairs,
                    None,
                    schema_ir.source_mode,
                    sample_provider,
                    get_bloom,
                )
                if schema_ir.source_mode == "live_db" and ind_score is not None and ind_score < 0.85:
                    continue

                # Composite exact multi-column name + type alignment is high-precision
                explicit_or_log = 0.88 if self._has_unique_or_pk_constraint(dst_table, dst_pks) else 0.70
                type_exact = self._type_exactness(src_table, dst_table, matched_pairs)
                edge = self._build_edge(
                    src_table=src_table,
                    dst_table=dst_table,
                    join_pairs=matched_pairs,
                    source="inferred",
                    explicit_or_log=explicit_or_log,
                    ind_score=ind_score,
                    lexical=0.95,
                    type_exact=type_exact,
                    role_alias=None,
                    predicate_clause=None,
                    is_live=(schema_ir.source_mode == "live_db"),
                    explanation=f"{len(matched_pairs)}-column composite key match ({', '.join(dst_pks)}).",
                )
                self._register_edge(candidate_edges, edge, disabled)

        # Stage 2E: Polymorphic Association Discovery (<stem>_type + <stem>_id)
        for src_table in schema_ir.tables:
            poly_pairs = self._find_polymorphic_column_pairs(src_table)
            for type_col, id_col in poly_pairs:
                type_values = self._collect_discriminator_values(type_col)
                for raw_val in type_values:
                    val_stem = normalize_entity_stem(raw_val)
                    for dst_table in schema_ir.tables:
                        if dst_table.fqn == src_table.fqn:
                            continue
                        if normalize_entity_stem(dst_table.short_name) != val_stem:
                            continue
                        dst_pks = inferred_pks.get(dst_table.fqn, [])
                        if len(dst_pks) != 1:
                            continue
                        dst_pk_col = dst_table.get_column(dst_pks[0])
                        if not dst_pk_col or dst_pk_col.type_family != id_col.type_family:
                            continue

                        pred_clause = f"{src_table.fqn}.{type_col.name} = '{raw_val}'"
                        ind_score = self._compute_ind_score(
                            src_table,
                            dst_table,
                            [(id_col.name, dst_pk_col.name)],
                            pred_clause,
                            schema_ir.source_mode,
                            sample_provider,
                            get_bloom,
                            predicate_tuple=(type_col.name, raw_val),
                        )
                        if schema_ir.source_mode == "live_db" and ind_score is not None and ind_score < 0.85:
                            continue

                        type_exact = self._type_exactness(src_table, dst_table, [(id_col.name, dst_pk_col.name)])
                        edge = self._build_edge(
                            src_table=src_table,
                            dst_table=dst_table,
                            join_pairs=[(id_col.name, dst_pk_col.name)],
                            source="polymorphic",
                            explicit_or_log=0.80 if type_col.check_enum_values else 0.72,
                            ind_score=ind_score,
                            lexical=0.92,
                            type_exact=type_exact,
                            role_alias=f"{raw_val.lower()}_target",
                            predicate_clause=pred_clause,
                            is_live=(schema_ir.source_mode == "live_db"),
                            explanation=(
                                f"Polymorphic ({type_col.name}, {id_col.name}) discriminator '{raw_val}' -> {dst_table.short_name}."
                            ),
                        )
                        self._register_edge(candidate_edges, edge, disabled)

        # Layer 2 Manual Overrides (always win with weight 0.10 and confidence 1.00)
        for m_edge in manual_edges or []:
            self._register_edge(candidate_edges, m_edge, disabled, force_override=True)

        all_edges = list(candidate_edges.values())

        # Stage 3C: Classify M:N Bridge Tables and adjust bridge hop weights
        bridge_tables = self._classify_bridge_tables(schema_ir, all_edges, inferred_pks)
        bridge_set = set(bridge_tables)
        for edge in all_edges:
            if edge.src_table in bridge_set and edge.source not in ("manual", "explicit"):
                edge.edge_weight = round(edge.edge_weight + 0.60, 2)

        all_edges.sort(key=lambda e: (-e.confidence, e.edge_weight, e.src_table, e.dst_table))
        return PKFKInferenceResult(
            inferred_pks=inferred_pks,
            bridge_tables=bridge_tables,
            edges=all_edges,
        )

    # ------------------------------------------------------------------
    # Stage 1 Helpers: Single & Composite PK Detection
    # ------------------------------------------------------------------

    def _detect_primary_key(
        self,
        table: TableIR,
        source_mode: str,
        sample_provider: Optional[LiveSampleProvider],
    ) -> list[str]:
        # 1. Explicit table-level or inline PK
        for con in table.constraints:
            if con.kind == "primary_key" and con.columns:
                return list(con.columns)
        explicit_single = [c.name for c in table.columns if c.is_explicit_pk]
        if explicit_single:
            return explicit_single

        # 2. Score single-column PK candidates
        best_col: Optional[str] = None
        best_score = 0.0
        table_stem = normalize_entity_stem(table.short_name)

        for col in table.columns:
            if col.type_family not in PK_ELIGIBLE_FAMILIES:
                continue
            if col.stats and col.stats.avg_length and col.stats.avg_length > 64:
                continue

            score = 0.0
            if col.is_unique and not col.nullable:
                score = 1.0
            else:
                if source_mode == "live_db" and col.stats:
                    null_ok = (col.stats.null_ratio is not None and col.stats.null_ratio == 0.0) or not col.nullable
                    if null_ok and col.stats.approx_ndv and table.est_rows and table.est_rows > 0:
                        uniq_ratio = col.stats.approx_ndv / table.est_rows
                        if uniq_ratio >= 0.99:
                            score += 0.65
                col_l = col.name.lower()
                col_stem = normalize_entity_stem(strip_key_suffix(col_l))
                lexical_pk = col_l in ("id", "uuid", "pk") or (
                    col_stem == table_stem and col_l.endswith(KEY_SUFFIXES)
                )
                if lexical_pk:
                    score += 0.35 if source_mode == "live_db" else 0.65
                if col.is_identity:
                    score += 0.25
                if not col.nullable:
                    score += 0.15

            score = min(1.0, score)
            if score > best_score:
                best_score = score
                best_col = col.name

        if best_col and best_score >= self.config.pk_confidence_threshold:
            return [best_col]

        # 3. Composite PK Detection (Explicit composite UNIQUE -> Live sample -> Bridge heuristic)
        for con in table.constraints:
            if con.kind == "unique" and 2 <= len(con.columns) <= 3:
                return list(con.columns)

        key_like_cols = [
            c
            for c in table.columns
            if not c.nullable
            and c.type_family in COMPOSITE_PK_ELIGIBLE_FAMILIES
            and (c.name.lower().endswith(KEY_SUFFIXES) or c.name.lower() in ("line_num", "seq", "tenant_id"))
        ]

        if source_mode == "live_db" and sample_provider is not None and len(key_like_cols) >= 2:
            for r in (2, 3):
                for combo in itertools.combinations(key_like_cols, r):
                    col_names = tuple(c.name for c in combo)
                    samples = sample_provider.get_column_sample(table.fqn, col_names, limit=1000)
                    if samples and len(set(samples)) / len(samples) >= 0.995:
                        return list(col_names)

        # Bridge-table composite PK fallback (exactly 2 *_id cols + <= 3 non-key cols)
        id_cols = [c.name for c in key_like_cols if c.name.lower().endswith(("_id", "_uuid", "_no", "_code"))]
        if len(id_cols) == 2 and (len(table.columns) - 2) <= 3:
            return id_cols

        return [best_col] if (best_col and best_score >= 0.65) else []

    # ------------------------------------------------------------------
    # Stage 2 & 3 Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _index_mined_joins(
        mined_joins: list[MinedJoinObservation],
    ) -> dict[tuple[str, str, tuple[tuple[str, str], ...]], float]:
        idx: dict[tuple[str, str, tuple[tuple[str, str], ...]], float] = {}
        for obs in mined_joins:
            strength = min(1.0, 0.72 + 0.08 * math.log2(obs.frequency + 1))
            pairs_fwd = tuple((a.lower(), b.lower()) for a, b in obs.join_pairs)
            pairs_rev = tuple((b.lower(), a.lower()) for a, b in obs.join_pairs)
            idx[(obs.src_table, obs.dst_table, pairs_fwd)] = strength
            idx[(obs.dst_table, obs.src_table, pairs_rev)] = strength
        return idx

    @staticmethod
    def _orient_join(
        t1: TableIR,
        t2: TableIR,
        pairs: list[tuple[str, str]],
        inferred_pks: dict[str, list[str]],
    ) -> tuple[TableIR, TableIR, list[tuple[str, str]]]:
        t1_cols = {a.lower() for a, _ in pairs}
        t2_cols = {b.lower() for _, b in pairs}
        pk1 = {c.lower() for c in inferred_pks.get(t1.fqn, [])}
        pk2 = {c.lower() for c in inferred_pks.get(t2.fqn, [])}
        if pk2 and t2_cols == pk2 and t1_cols != pk1:
            return t1, t2, pairs
        if pk1 and t1_cols == pk1 and t2_cols != pk2:
            return t2, t1, [(b, a) for a, b in pairs]
        # Default: larger table is the N-side (src), smaller table is the 1-side (dst)
        if (t1.est_rows or 0) < (t2.est_rows or 0):
            return t2, t1, [(b, a) for a, b in pairs]
        return t1, t2, pairs

    @staticmethod
    def _type_families_compatible(
        src_t: TableIR, dst_t: TableIR, pairs: list[tuple[str, str]]
    ) -> bool:
        for sc, dc in pairs:
            c1 = src_t.get_column(sc)
            c2 = dst_t.get_column(dc)
            if not c1 or not c2 or c1.type_family != c2.type_family:
                return False
        return True

    @staticmethod
    def _type_exactness(
        src_t: TableIR, dst_t: TableIR, pairs: list[tuple[str, str]]
    ) -> float:
        exact = 0
        for sc, dc in pairs:
            c1 = src_t.get_column(sc)
            c2 = dst_t.get_column(dc)
            if c1 and c2 and c1.raw_type.lower() == c2.raw_type.lower():
                exact += 1
        return 1.0 if exact == len(pairs) else 0.85

    @staticmethod
    def _pair_lexical_score(
        src_t: TableIR, dst_t: TableIR, pairs: list[tuple[str, str]]
    ) -> tuple[float, Optional[str]]:
        if len(pairs) == 1:
            return lexical_fk_affinity(pairs[0][0], dst_t, pairs[0][1])
        scores = [1.0 if sc.lower() == dc.lower() else 0.7 for sc, dc in pairs]
        return sum(scores) / len(scores), None

    @staticmethod
    def _range_contained(src_col: ColumnIR, dst_col: ColumnIR) -> bool:
        if not (src_col.stats and dst_col.stats):
            return True
        smin, smax = src_col.stats.min_val, src_col.stats.max_val
        dmin, dmax = dst_col.stats.min_val, dst_col.stats.max_val
        if isinstance(smin, (int, float)) and isinstance(dmin, (int, float)):
            if smin < dmin:
                return False
        if isinstance(smax, (int, float)) and isinstance(dmax, (int, float)):
            if smax > dmax:
                return False
        return True

    def _fails_anti_triviality(self, src_col: ColumnIR, lexical_score: float) -> bool:
        if src_col.type_family != TypeFamily.INT or not src_col.stats:
            return False
        smax = src_col.stats.max_val
        if (
            isinstance(smax, (int, float))
            and smax <= self.config.anti_triviality_max_int
            and lexical_score < self.config.anti_triviality_min_lexical
        ):
            return True
        return False

    @staticmethod
    def _compute_ind_score(
        src_t: TableIR,
        dst_t: TableIR,
        pairs: list[tuple[str, str]],
        predicate_clause: Optional[str],
        source_mode: str,
        sample_provider: Optional[LiveSampleProvider],
        get_bloom: Any,
        predicate_tuple: Optional[tuple[str, str]] = None,
    ) -> Optional[float]:
        if source_mode != "live_db":
            return None
        dst_cols = tuple(dc for _, dc in pairs)
        src_cols = tuple(sc for sc, _ in pairs)
        bloom = get_bloom(dst_t, dst_cols)
        if bloom is None:
            return None

        if sample_provider is not None:
            samples = sample_provider.get_column_sample(
                src_t.fqn, src_cols, predicate=predicate_tuple, limit=1000
            )
        elif len(src_cols) == 1:
            col = src_t.get_column(src_cols[0])
            samples = col.stats.sample_values if (col and col.stats) else []
        else:
            samples = []

        if not samples:
            return None
        return round(bloom.inclusion_ratio(samples), 4)

    @staticmethod
    def _find_polymorphic_column_pairs(table: TableIR) -> list[tuple[ColumnIR, ColumnIR]]:
        by_name = {c.name.lower(): c for c in table.columns}
        pairs: list[tuple[ColumnIR, ColumnIR]] = []
        for col in table.columns:
            lower = col.name.lower()
            if lower.endswith("_type") and col.type_family == TypeFamily.STRING:
                stem = lower[: -len("_type")]
                for id_suffix in ("_id", "_uuid"):
                    partner = by_name.get(stem + id_suffix)
                    if partner and partner.type_family in (TypeFamily.INT, TypeFamily.UUID, TypeFamily.STRING):
                        pairs.append((col, partner))
                        break
        return pairs

    @staticmethod
    def _collect_discriminator_values(type_col: ColumnIR) -> list[str]:
        vals: list[str] = []
        if type_col.stats and type_col.stats.enum_values:
            vals.extend(ev.val for ev in type_col.stats.enum_values)
        if type_col.check_enum_values:
            vals.extend(type_col.check_enum_values)
        # Preserve order while deduplicating
        seen: set[str] = set()
        out: list[str] = []
        for v in vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    @staticmethod
    def _has_unique_or_pk_constraint(table: TableIR, cols: list[str]) -> bool:
        target = {c.lower() for c in cols}
        for con in table.constraints:
            if con.kind in ("primary_key", "unique") and {c.lower() for c in con.columns} == target:
                return True
        return False

    @staticmethod
    def _detect_cardinality(src_t: TableIR, join_pairs: list[tuple[str, str]]) -> str:
        if len(join_pairs) == 1:
            col = src_t.get_column(join_pairs[0][0])
            if col:
                if col.is_explicit_pk or col.is_unique:
                    return "1:1"
                if col.stats and col.stats.approx_ndv and src_t.est_rows and src_t.est_rows > 0:
                    if col.stats.approx_ndv / src_t.est_rows >= 0.99:
                        return "1:1"
        return "N:1"

    def _build_edge(
        self,
        src_table: TableIR,
        dst_table: TableIR,
        join_pairs: list[tuple[str, str]],
        source: EdgeSource,
        explicit_or_log: float,
        ind_score: Optional[float],
        lexical: float,
        type_exact: float,
        role_alias: Optional[str],
        predicate_clause: Optional[str],
        is_live: bool,
        explanation: str,
    ) -> JoinEdge:
        if source == "explicit":
            confidence = 1.0
        elif is_live and ind_score is not None:
            confidence = (
                0.40 * explicit_or_log
                + 0.30 * ind_score
                + 0.20 * lexical
                + 0.10 * type_exact
            )
            # Strong live-DB signal without query logs: 98%+ IND + >=0.88 lexical => auto-active
            if explicit_or_log == 0.0 and ind_score >= self.config.ind_strong_threshold and lexical >= 0.88:
                confidence = max(confidence, 0.91)
            # High-frequency query log + verified IND floors at 0.94
            if source == "log_mined" and explicit_or_log >= 0.85 and ind_score >= self.config.ind_strong_threshold:
                confidence = max(confidence, 0.94)
            # Polymorphic discriminator with verified IND floors cleanly at 0.91
            if source == "polymorphic" and ind_score >= self.config.ind_strong_threshold:
                confidence = max(confidence, 0.91)
        else:
            confidence = (
                0.45 * explicit_or_log
                + 0.40 * lexical
                + 0.15 * type_exact
            )

        confidence = round(min(1.0, max(0.0, confidence)), 3)

        if source == "explicit" or confidence >= self.config.auto_active_threshold:
            status: GovernanceStatus = "active"
        elif confidence >= self.config.pending_review_threshold:
            status = "pending_review"
        else:
            status = "rejected"

        if source == "explicit":
            weight = 0.10
        elif source == "log_mined":
            weight = 0.20
        elif source == "polymorphic":
            weight = 0.80
        elif confidence >= self.config.auto_active_threshold:
            weight = 0.50
        else:
            weight = 1.25

        cardinality = self._detect_cardinality(src_table, join_pairs)
        target_label = role_alias or dst_table.short_name
        edge_name = f"{src_table.short_name}_to_{target_label}"
        sig = f"{src_table.fqn}|{'+'.join(sc for sc, _ in join_pairs)}->{dst_table.fqn}|{predicate_clause or ''}"
        edge_id = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]

        return JoinEdge(
            edge_id=edge_id,
            edge_name=edge_name,
            src_table=src_table.fqn,
            dst_table=dst_table.fqn,
            join_pairs=join_pairs,
            cardinality=cardinality,  # type: ignore[arg-type]
            source=source,
            confidence=confidence,
            status=status,
            edge_weight=weight,
            predicate_clause=predicate_clause,
            role_alias=role_alias,
            is_composite=len(join_pairs) > 1,
            is_polymorphic=predicate_clause is not None,
            signals={
                "explicit_or_log": round(explicit_or_log, 3),
                "ind_score": round(ind_score, 3) if ind_score is not None else None,
                "lexical_affinity": round(lexical, 3),
                "type_exactness": round(type_exact, 3),
            },
            explanation=explanation,
        )

    @staticmethod
    def _register_edge(
        store: dict[str, JoinEdge],
        edge: JoinEdge,
        disabled: set[str],
        force_override: bool = False,
    ) -> None:
        canon_sig = edge.canonical_signature()
        is_disabled = canon_sig in disabled or edge.edge_name.lower() in disabled
        if not is_disabled and not edge.is_composite and not edge.is_polymorphic:
            simple_sig = (
                f"{edge.src_table.split('.')[-1]}.{edge.join_pairs[0][0]} -> "
                f"{edge.dst_table.split('.')[-1]}.{edge.join_pairs[0][1]}"
            ).lower()
            full_sig = (
                f"{edge.src_table}.{edge.join_pairs[0][0]} -> "
                f"{edge.dst_table}.{edge.join_pairs[0][1]}"
            ).lower()
            is_disabled = simple_sig in disabled or full_sig in disabled

        if not force_override and is_disabled:
            edge.status = "disabled"

        existing = store.get(canon_sig)
        if force_override or existing is None or edge.confidence > existing.confidence:
            store[canon_sig] = edge

    @staticmethod
    def _classify_bridge_tables(
        schema_ir: CanonicalSchemaIR,
        edges: list[JoinEdge],
        inferred_pks: dict[str, list[str]],
    ) -> list[str]:
        outgoing_by_table: dict[str, list[JoinEdge]] = {}
        for e in edges:
            if e.status in ("active", "pending_review") and e.cardinality == "N:1":
                outgoing_by_table.setdefault(e.src_table, []).append(e)

        bridges: list[str] = []
        for table in schema_ir.tables:
            out_edges = outgoing_by_table.get(table.fqn, [])
            if len(out_edges) < 2:
                continue
            fk_cols = {sc.lower() for e in out_edges for sc, _ in e.join_pairs}
            pk_cols = {c.lower() for c in inferred_pks.get(table.fqn, [])}
            non_key_count = len([c for c in table.columns if c.name.lower() not in fk_cols])
            if len(fk_cols) >= 2 and non_key_count <= 3 and (not pk_cols or pk_cols.issubset(fk_cols)):
                table.role_hint = "bridge"
                bridges.append(table.fqn)
        return bridges

    @staticmethod
    def _explain_inferred(
        src_col: str,
        dst_short: str,
        lex: float,
        ind: Optional[float],
        role_alias: Optional[str],
    ) -> str:
        parts = [f"Lexical affinity {lex:.2f} to {dst_short}"]
        if role_alias:
            parts.append(f"role_alias='{role_alias}'")
        if ind is not None:
            parts.append(f"Bloom IND {ind * 100:.1f}%")
        return "; ".join(parts) + "."
