"""Hardened 4-Stage Deterministic PK/FK, Composite, Role-Playing & Polymorphic Discovery Engine.

Key hardening upgrades over legacy ``meridian_bi/engine/pk_fk_engine.py``:
  - True O(C) type-family & arity-bucketed blocking (zero O(T^2 * C) full cross-product loops).
  - Stage 1 composite PK combinations ordered by descending NDV product.
  - Stage 2D 2-3 column composite FK alignment supporting exact, abbreviated, and role-prefixed keys.
  - Stage 2E polymorphic (<stem>_type + <stem>_id/_uuid) STI namespace normalization & predicated IND.
  - Stage 3 O(1) Min/Max range containment (single & composite) + Anti-Triviality guard
    (``max <= 50`` and ``lexical < 0.30``) + SHA-256 Bloom IND verification.
  - Stage 4 permanent negative-constraint suppression via ``RejectedRelationConstraint``
    matched on order-independent ``RelationshipEdge.canonical_signature()``.
  - Fact-to-fact hop penalty (``2.50``) and M:N bridge hop penalty (``+0.60``).
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from typing import Any, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.engine.ddl_parser import MinedJoinObservation
from meridian_bi.feedback_engine.models import RejectedRelationConstraint
from meridian_bi.relation_engine.ind_verifier import (
    BloomFilter,
    LiveSampleProvider,
    check_composite_range_containment,
    check_range_containment,
    fails_anti_triviality_guard,
    verify_inclusion_dependency,
)
from meridian_bi.relation_engine.lexical import (
    GENERIC_KEY_NAMES,
    KEY_SUFFIXES,
    SELF_REF_ROLE_PREFIXES,
    USER_ROLE_PREFIXES,
    USER_TABLE_STEMS,
    align_composite_fk_columns,
    lexical_fk_affinity,
    normalize_entity_stem,
    strip_key_suffix,
    strip_role_prefix,
    strip_sti_namespace,
)
from meridian_bi.schema_ir.models import (
    CanonicalSchemaIR,
    ColumnIR,
    ColumnStats,
    EdgeSource,
    EnumValueStat,
    ExplicitConstraintIR,
    GovernanceState,
    JoinPair,
    RelationshipEdge,
    TableIR,
    TypeFamily,
)

PK_ELIGIBLE_FAMILIES: frozenset[TypeFamily] = frozenset(
    {TypeFamily.INT, TypeFamily.UUID, TypeFamily.STRING}
)
COMPOSITE_PK_ELIGIBLE_FAMILIES: frozenset[TypeFamily] = frozenset(
    {TypeFamily.INT, TypeFamily.UUID, TypeFamily.STRING, TypeFamily.DATE}
)
COMPOSITE_KEY_NAME_HINTS: frozenset[str] = frozenset(
    {"line_num", "line_no", "seq", "seq_no", "tenant_id", "company_code", "fiscal_year"}
)


class DiscoveryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_active_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    pending_review_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    ind_strong_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    ind_min_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    anti_triviality_max_int: int = Field(default=50, ge=1)
    anti_triviality_min_lexical: float = Field(default=0.30, ge=0.0, le=1.0)
    pk_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    fact_to_fact_weight: float = Field(default=2.50, gt=0.0)
    bridge_hop_penalty: float = Field(default=0.60, ge=0.0)


class RelationDiscoveryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inferred_pks: dict[str, list[str]] = Field(default_factory=dict)
    bridge_tables: list[str] = Field(default_factory=list)
    edges: list[RelationshipEdge] = Field(default_factory=list)
    suppressed_edges: list[RelationshipEdge] = Field(default_factory=list)

    @property
    def active_edges(self) -> list[RelationshipEdge]:
        return [e for e in self.edges if e.governance_state == GovernanceState.ACTIVE]

    @property
    def pending_edges(self) -> list[RelationshipEdge]:
        return [e for e in self.edges if e.governance_state == GovernanceState.PENDING_REVIEW]


def _map_legacy_type_family(raw_family: Any) -> TypeFamily:
    val = raw_family.value if hasattr(raw_family, "value") else str(raw_family)
    val_u = val.upper()
    if val_u in ("FLOAT", "DOUBLE", "REAL", "NUMERIC", "DECIMAL"):
        return TypeFamily.DECIMAL
    if val_u in TypeFamily.__members__:
        return TypeFamily[val_u]
    return TypeFamily.OTHER


def ensure_canonical_ir(schema_ir: Any) -> CanonicalSchemaIR:
    """Adapt either canonical Pydantic ``CanonicalSchemaIR`` or legacy dataclass IR."""
    if isinstance(schema_ir, CanonicalSchemaIR):
        return schema_ir

    tables: dict[str, TableIR] = {}
    for legacy_t in getattr(schema_ir, "tables", ()):
        parts = legacy_t.fqn.split(".", 1)
        schema_name = parts[0] if len(parts) == 2 else "public"
        table_name = parts[1] if len(parts) == 2 else parts[0]

        cols: dict[str, ColumnIR] = {}
        for lc in legacy_t.columns:
            enum_stats: list[EnumValueStat] = []
            seen_vals: set[str] = set()
            if lc.stats and getattr(lc.stats, "enum_values", None):
                for ev in lc.stats.enum_values:
                    val = str(getattr(ev, "val", getattr(ev, "value", "")))
                    freq = getattr(ev, "freq", getattr(ev, "frequency_ratio", None))
                    if val and val not in seen_vals:
                        seen_vals.add(val)
                        enum_stats.append(EnumValueStat(value=val, frequency_ratio=freq))
            for chk in getattr(lc, "check_enum_values", ()) or ():
                s_chk = str(chk)
                if s_chk and s_chk not in seen_vals:
                    seen_vals.add(s_chk)
                    enum_stats.append(EnumValueStat(value=s_chk))

            col_stats = ColumnStats(
                row_count_est=legacy_t.est_rows,
                ndv=lc.stats.approx_ndv if lc.stats else None,
                null_ratio=lc.stats.null_ratio if lc.stats else None,
                min_val=lc.stats.min_val if lc.stats else None,
                max_val=lc.stats.max_val if lc.stats else None,
                avg_len=lc.stats.avg_length if lc.stats else None,
                is_unique=lc.is_unique or lc.is_explicit_pk,
                sample_values=list(lc.stats.sample_values) if lc.stats else [],
                enum_values=enum_stats,
            )
            cols[lc.name] = ColumnIR(
                name=lc.name,
                raw_type=lc.raw_type or "text",
                type_family=_map_legacy_type_family(lc.type_family),
                nullable=lc.nullable,
                is_pk_declared=lc.is_explicit_pk,
                is_unique_declared=lc.is_unique,
                is_indexed=lc.is_identity or lc.is_unique or lc.is_explicit_pk,
                comment=lc.comment or None,
                is_pii_candidate=bool(lc.stats and lc.stats.pii_candidate),
                stats=col_stats,
            )

        explicit_pks: list[list[str]] = []
        explicit_fks: list[ExplicitConstraintIR] = []
        for con in legacy_t.constraints:
            if con.kind == "primary_key" and con.columns:
                explicit_pks.append(list(con.columns))
            elif con.kind == "unique" and con.columns:
                explicit_fks.append(
                    ExplicitConstraintIR(
                        name=con.name,
                        constraint_type="UNIQUE",
                        columns=list(con.columns),
                    )
                )
            elif con.kind == "foreign_key" and con.columns and con.ref_table:
                explicit_fks.append(
                    ExplicitConstraintIR(
                        name=con.name,
                        constraint_type="FOREIGN_KEY",
                        columns=list(con.columns),
                        ref_table=con.ref_table,
                        ref_columns=list(con.ref_columns),
                    )
                )

        tbl = TableIR(
            schema_name=schema_name,
            table_name=table_name,
            dialect=getattr(schema_ir, "dialect", "postgres"),
            row_count_est=legacy_t.est_rows,
            comment=legacy_t.comment or None,
            columns=cols,
            explicit_pks=explicit_pks,
            explicit_fks=explicit_fks,
            inferred_pk_columns=list(legacy_t.inferred_pk_columns),
            table_role=legacy_t.role_hint,
        )
        tbl.compute_fingerprint()
        tables[tbl.fq_name] = tbl

    mode = getattr(schema_ir, "source_mode", "ddl_only")
    return CanonicalSchemaIR(
        tenant_id=getattr(schema_ir, "tenant_id", "default"),
        connection_id=getattr(schema_ir, "connection_id", "legacy-adapter"),
        dialect=getattr(schema_ir, "dialect", "postgres"),
        schema_version=int(getattr(schema_ir, "compiled_version", 1)),
        ingestion_mode="live_db" if mode == "live_db" else "ddl_only",
        tables=tables,
    )


class RelationDiscoveryEngine:
    """Hardened 4-stage deterministic PK/FK discovery engine producing canonical ``RelationshipEdge``s."""

    def __init__(self, config: DiscoveryConfig | None = None) -> None:
        self.config = config or DiscoveryConfig()

    def discover(
        self,
        schema_ir: CanonicalSchemaIR | Any,
        *,
        mined_joins: Sequence[MinedJoinObservation] | None = None,
        sample_provider: LiveSampleProvider | None = None,
        manual_edges: Sequence[RelationshipEdge] | None = None,
        rejected_constraints: Sequence[RejectedRelationConstraint] | None = None,
        rejected_signatures: set[str] | None = None,
    ) -> RelationDiscoveryResult:
        ir = ensure_canonical_ir(schema_ir)
        is_live = ir.ingestion_mode in ("live_db", "hybrid")
        mined_joins = list(mined_joins or ())

        # Build canonical negative-constraint lookup set (order-independent composite + polymorphic safe)
        rejected_sig_set: set[str] = {s.lower().strip() for s in (rejected_signatures or set())}
        for rc in rejected_constraints or ():
            rejected_sig_set.add(rc.canonical_signature.lower().strip())

        tables_list = list(ir.tables.values())
        table_lookup = self._build_table_lookup(tables_list)

        # ------------------------------------------------------------------
        # Stage 1: Single & Composite (2-3 col) Primary Key Detection
        # ------------------------------------------------------------------
        inferred_pks: dict[str, list[str]] = {}
        for tbl in tables_list:
            pk_cols, pk_conf = self._detect_primary_key(tbl, is_live, sample_provider)
            tbl.inferred_pk_columns = pk_cols
            tbl.inferred_pk_confidence = pk_conf
            inferred_pks[tbl.fq_name] = pk_cols

        # ------------------------------------------------------------------
        # Stage 2 Pre-Indexing: O(C) Type-Family, Stem & Arity Buckets
        # ------------------------------------------------------------------
        single_pk_by_family: dict[TypeFamily, list[tuple[TableIR, ColumnIR]]] = {}
        single_pk_by_stem: dict[tuple[TypeFamily, str], list[tuple[TableIR, ColumnIR]]] = {}
        user_tables_by_family: dict[TypeFamily, list[tuple[TableIR, ColumnIR]]] = {}
        composite_pk_by_sig: dict[tuple[TypeFamily, ...], list[tuple[TableIR, list[ColumnIR]]]] = {}
        tables_by_stem: dict[str, list[TableIR]] = {}

        for tbl in tables_list:
            t_stem = normalize_entity_stem(tbl.table_name)
            tables_by_stem.setdefault(t_stem, []).append(tbl)
            pk_cols = inferred_pks.get(tbl.fq_name, [])
            if len(pk_cols) == 1:
                pk_col = self._get_col(tbl, pk_cols[0])
                if pk_col is not None:
                    single_pk_by_family.setdefault(pk_col.type_family, []).append((tbl, pk_col))
                    single_pk_by_stem.setdefault((pk_col.type_family, t_stem), []).append(
                        (tbl, pk_col)
                    )
                    pk_l = pk_col.name.lower()
                    if pk_l not in GENERIC_KEY_NAMES:
                        single_pk_by_stem.setdefault(
                            (pk_col.type_family, normalize_entity_stem(pk_l)), []
                        ).append((tbl, pk_col))
                        single_pk_by_stem.setdefault(
                            (pk_col.type_family, normalize_entity_stem(strip_key_suffix(pk_l))), []
                        ).append((tbl, pk_col))
                    if t_stem in USER_TABLE_STEMS:
                        user_tables_by_family.setdefault(pk_col.type_family, []).append(
                            (tbl, pk_col)
                        )
            elif 2 <= len(pk_cols) <= 3:
                pk_objs = [self._get_col(tbl, c) for c in pk_cols]
                if all(c is not None for c in pk_objs):
                    resolved_objs = [c for c in pk_objs if c is not None]
                    sig = tuple(sorted((c.type_family for c in resolved_objs), key=lambda f: f.value))
                    composite_pk_by_sig.setdefault(sig, []).append((tbl, resolved_objs))

        mined_index = self._index_mined_joins(mined_joins)
        bloom_cache: dict[tuple[str, tuple[str, ...]], BloomFilter | None] = {}
        candidate_edges: dict[str, RelationshipEdge] = {}
        suppressed_edges: dict[str, RelationshipEdge] = {}

        def register(edge: RelationshipEdge, *, force_override: bool = False) -> None:
            sig = edge.canonical_signature()
            if not force_override and (
                sig in rejected_sig_set or edge.edge_name.lower() in rejected_sig_set
            ):
                suppressed = edge.model_copy(
                    update={"governance_state": GovernanceState.REJECTED}
                )
                suppressed_edges[sig] = suppressed
                return
            existing = candidate_edges.get(sig)
            if force_override or existing is None or edge.confidence > existing.confidence:
                candidate_edges[sig] = edge

        # ------------------------------------------------------------------
        # Stage 2A: Explicit Foreign Key Constraints (Confidence = 1.00)
        # ------------------------------------------------------------------
        for src_tbl in tables_list:
            for con in src_tbl.explicit_fks:
                if con.constraint_type != "FOREIGN_KEY" or not con.ref_table or not con.ref_columns:
                    continue
                dst_tbl = self._resolve_table(con.ref_table, table_lookup)
                if dst_tbl is None:
                    continue
                pairs = list(zip(con.columns, con.ref_columns))
                if not pairs or len(pairs) > 3:
                    continue
                if dst_tbl.fq_name == src_tbl.fq_name and all(sc.lower() == dc.lower() for sc, dc in pairs):
                    continue
                _, role_alias = (
                    lexical_fk_affinity(
                        pairs[0][0],
                        dst_tbl,
                        pairs[0][1],
                        is_self_ref=(dst_tbl.fq_name == src_tbl.fq_name),
                    )
                    if len(pairs) == 1
                    else (1.0, None)
                )
                edge = self._build_edge(
                    src_table=src_tbl,
                    dst_table=dst_tbl,
                    join_pairs=pairs,
                    source=EdgeSource.EXPLICIT,
                    explicit_or_log=1.0,
                    ind_score=1.0 if is_live else None,
                    lexical=1.0,
                    type_exact=1.0,
                    role_alias=role_alias,
                    predicate_clause=None,
                    is_live=is_live,
                    explanation="Explicit FOREIGN KEY constraint from catalog/DDL.",
                )
                register(edge)

        # ------------------------------------------------------------------
        # Stage 2B: Query-Log AST Mined Joins
        # ------------------------------------------------------------------
        for obs in mined_joins:
            src_t = self._resolve_table(obs.src_table, table_lookup)
            dst_t = self._resolve_table(obs.dst_table, table_lookup)
            if src_t is None or dst_t is None or src_t.fq_name == dst_t.fq_name:
                continue
            if not (1 <= len(obs.join_pairs) <= 3):
                continue
            s_tbl, d_tbl, pairs = self._orient_join(src_t, dst_t, list(obs.join_pairs), inferred_pks)
            if not self._type_families_compatible(s_tbl, d_tbl, pairs):
                continue

            if is_live and not check_composite_range_containment(s_tbl, d_tbl, pairs):
                continue

            ind_score = (
                verify_inclusion_dependency(
                    s_tbl,
                    d_tbl,
                    pairs,
                    sample_provider=sample_provider,
                    bloom_cache=bloom_cache,
                )
                if is_live
                else None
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
                source=EdgeSource.POLYMORPHIC if obs.predicate_clause else EdgeSource.LOG_MINED,
                explicit_or_log=log_strength,
                ind_score=ind_score,
                lexical=max(lex_score, 0.70),
                type_exact=type_exact,
                role_alias=role_alias,
                predicate_clause=obs.predicate_clause,
                is_live=is_live,
                explanation=(
                    f"Mined from {obs.frequency} historical queries across "
                    f"{len(obs.distinct_users)} user(s)."
                ),
            )
            register(edge)

        # ------------------------------------------------------------------
        # Stage 2C: O(C) Type-Family & Stem-Blocked Single & Role-Playing FKs
        # ------------------------------------------------------------------
        for src_tbl in tables_list:
            for src_col in src_tbl.columns.values():
                if src_col.type_family not in PK_ELIGIBLE_FAMILIES:
                    continue

                src_lower = src_col.name.lower()
                role_prefix, remainder = strip_role_prefix(src_lower)
                rem_stem = normalize_entity_stem(strip_key_suffix(remainder))
                full_stem = normalize_entity_stem(strip_key_suffix(src_lower))
                norm_full = normalize_entity_stem(src_lower)

                # Gather O(1) stem-matched destination candidates first
                candidate_targets: dict[str, tuple[TableIR, ColumnIR]] = {}
                for lookup_stem in (full_stem, rem_stem, norm_full):
                    for dt, dpk in single_pk_by_stem.get((src_col.type_family, lookup_stem), ()):
                        candidate_targets[dt.fq_name] = (dt, dpk)

                # User-actor role columns (created_by, updated_by_id, owner_id) -> user tables
                if role_prefix in USER_ROLE_PREFIXES and remainder in GENERIC_KEY_NAMES:
                    for dt, dpk in user_tables_by_family.get(src_col.type_family, ()):
                        candidate_targets[dt.fq_name] = (dt, dpk)

                # Self-referential hierarchical FKs (parent_id, manager_id)
                if role_prefix in SELF_REF_ROLE_PREFIXES:
                    self_pks = inferred_pks.get(src_tbl.fq_name, [])
                    if len(self_pks) == 1:
                        spk = self._get_col(src_tbl, self_pks[0])
                        if spk is not None and spk.type_family == src_col.type_family and spk.name.lower() != src_lower:
                            candidate_targets[src_tbl.fq_name] = (src_tbl, spk)

                # Token-level blocking & Live-DB key-suffix fallback within same type_family bucket
                is_key_like = src_lower.endswith(KEY_SUFFIXES)
                if is_key_like:
                    for dt, dpk in single_pk_by_family.get(src_col.type_family, ()):
                        if dt.fq_name not in candidate_targets:
                            candidate_targets[dt.fq_name] = (dt, dpk)

                for dst_tbl, dst_pk_col in candidate_targets.values():
                    is_self = dst_tbl.fq_name == src_tbl.fq_name
                    lex_score, role_alias = lexical_fk_affinity(
                        src_col.name, dst_tbl, dst_pk_col.name, is_self_ref=is_self
                    )
                    log_sig = mined_index.get(
                        (src_tbl.fq_name, dst_tbl.fq_name, ((src_lower, dst_pk_col.name.lower()),)),
                        0.0,
                    )

                    if lex_score < self.config.anti_triviality_min_lexical and log_sig == 0.0:
                        if not is_live or not is_key_like or is_self:
                            continue

                    # Stage 3: O(1) Min/Max Containment + Anti-Triviality + Bloom IND
                    if is_live:
                        if not check_range_containment(src_col, dst_pk_col):
                            continue
                        if fails_anti_triviality_guard(
                            src_col,
                            lex_score,
                            max_int_ceiling=self.config.anti_triviality_max_int,
                            min_lexical_threshold=self.config.anti_triviality_min_lexical,
                        ):
                            continue
                        ind_score = verify_inclusion_dependency(
                            src_tbl,
                            dst_tbl,
                            [(src_col.name, dst_pk_col.name)],
                            sample_provider=sample_provider,
                            bloom_cache=bloom_cache,
                        )
                        if ind_score is not None:
                            min_ind = (
                                self.config.ind_strong_threshold
                                if lex_score < self.config.anti_triviality_min_lexical
                                else self.config.ind_min_threshold
                            )
                            if ind_score < min_ind and log_sig == 0.0:
                                continue
                    else:
                        ind_score = None

                    ddl_struct = (
                        0.75
                        if (not is_live and not src_col.nullable and lex_score >= 0.90)
                        else 0.0
                    )
                    explicit_or_log = max(log_sig, ddl_struct)
                    type_exact = self._type_exactness(
                        src_tbl, dst_tbl, [(src_col.name, dst_pk_col.name)]
                    )
                    edge = self._build_edge(
                        src_table=src_tbl,
                        dst_table=dst_tbl,
                        join_pairs=[(src_col.name, dst_pk_col.name)],
                        source=EdgeSource.LOG_MINED if log_sig > 0 else EdgeSource.INFERRED,
                        explicit_or_log=explicit_or_log,
                        ind_score=ind_score,
                        lexical=lex_score,
                        type_exact=type_exact,
                        role_alias=role_alias,
                        predicate_clause=None,
                        is_live=is_live,
                        explanation=self._explain_inferred(
                            src_col.name, dst_tbl.table_name, lex_score, ind_score, role_alias
                        ),
                    )
                    register(edge)

        # ------------------------------------------------------------------
        # Stage 2D: Arity-Blocked Composite FKs (k = 2, 3)
        # ------------------------------------------------------------------
        for src_tbl in tables_list:
            src_family_counts = Counter(c.type_family for c in src_tbl.columns.values())
            for req_sig, dst_entries in composite_pk_by_sig.items():
                req_counts = Counter(req_sig)
                if any(src_family_counts[fam] < cnt for fam, cnt in req_counts.items()):
                    continue  # Fast arity + type-family multiset rejection

                for dst_tbl, dst_pk_objs in dst_entries:
                    if dst_tbl.fq_name == src_tbl.fq_name:
                        continue
                    aligned = align_composite_fk_columns(src_tbl, dst_tbl, dst_pk_objs)
                    if aligned is None:
                        continue
                    matched_pairs, comp_lex, comp_role = aligned

                    if is_live and not check_composite_range_containment(
                        src_tbl, dst_tbl, matched_pairs
                    ):
                        continue

                    ind_score = (
                        verify_inclusion_dependency(
                            src_tbl,
                            dst_tbl,
                            matched_pairs,
                            sample_provider=sample_provider,
                            bloom_cache=bloom_cache,
                        )
                        if is_live
                        else None
                    )
                    if is_live and ind_score is not None and ind_score < 0.85:
                        continue

                    has_unique = self._has_unique_or_pk_constraint(
                        dst_tbl, [c.name for c in dst_pk_objs]
                    )
                    explicit_or_log = 0.88 if has_unique else 0.72
                    type_exact = self._type_exactness(src_tbl, dst_tbl, matched_pairs)
                    edge = self._build_edge(
                        src_table=src_tbl,
                        dst_table=dst_tbl,
                        join_pairs=matched_pairs,
                        source=EdgeSource.INFERRED,
                        explicit_or_log=explicit_or_log,
                        ind_score=ind_score,
                        lexical=comp_lex,
                        type_exact=type_exact,
                        role_alias=comp_role,
                        predicate_clause=None,
                        is_live=is_live,
                        explanation=(
                            f"{len(matched_pairs)}-column composite FK alignment "
                            f"({', '.join(f'{s}={d}' for s, d in matched_pairs)})."
                        ),
                    )
                    register(edge)

        # ------------------------------------------------------------------
        # Stage 2E: Polymorphic Association Discovery (<stem>_type + <stem>_id)
        # ------------------------------------------------------------------
        for src_tbl in tables_list:
            for type_col, id_col in self._find_polymorphic_column_pairs(src_tbl):
                for raw_val in self._collect_discriminator_values(type_col):
                    val_stem = normalize_entity_stem(strip_sti_namespace(raw_val))
                    for dst_tbl in tables_by_stem.get(val_stem, ()):
                        if dst_tbl.fq_name == src_tbl.fq_name:
                            continue
                        dst_pks = inferred_pks.get(dst_tbl.fq_name, [])
                        if len(dst_pks) != 1:
                            continue
                        dst_pk_col = self._get_col(dst_tbl, dst_pks[0])
                        if dst_pk_col is None or dst_pk_col.type_family != id_col.type_family:
                            continue

                        pred_clause = f"{src_tbl.fq_name}.{type_col.name} = '{raw_val}'"
                        ind_score = (
                            verify_inclusion_dependency(
                                src_tbl,
                                dst_tbl,
                                [(id_col.name, dst_pk_col.name)],
                                sample_provider=sample_provider,
                                bloom_cache=bloom_cache,
                                predicate_tuple=(type_col.name, raw_val),
                            )
                            if is_live
                            else None
                        )
                        if is_live and ind_score is not None and ind_score < 0.85:
                            continue

                        type_exact = self._type_exactness(
                            src_tbl, dst_tbl, [(id_col.name, dst_pk_col.name)]
                        )
                        edge = self._build_edge(
                            src_table=src_tbl,
                            dst_table=dst_tbl,
                            join_pairs=[(id_col.name, dst_pk_col.name)],
                            source=EdgeSource.POLYMORPHIC,
                            explicit_or_log=0.80 if type_col.stats.enum_values else 0.72,
                            ind_score=ind_score,
                            lexical=0.92,
                            type_exact=type_exact,
                            role_alias=f"{normalize_entity_stem(strip_sti_namespace(raw_val))}_target",
                            predicate_clause=pred_clause,
                            is_live=is_live,
                            explanation=(
                                f"Polymorphic ({type_col.name}='{raw_val}', {id_col.name}) "
                                f"-> {dst_tbl.table_name}.{dst_pk_col.name}."
                            ),
                        )
                        register(edge)

        # Layer 2 Manual Overrides (always win with weight 0.10, confidence 1.00)
        for m_edge in manual_edges or ():
            register(m_edge, force_override=True)

        all_edges = list(candidate_edges.values())

        # Stage 3C: Classify M:N Bridge Tables & apply bridge / fact-to-fact hop weights
        bridge_tables = self._classify_bridge_tables(ir, all_edges, inferred_pks)
        bridge_set = set(bridge_tables)
        adjusted_edges: list[RelationshipEdge] = []
        for edge in all_edges:
            new_weight = edge.edge_weight
            if edge.source not in (EdgeSource.MANUAL, EdgeSource.EXPLICIT):
                if edge.source_table in bridge_set:
                    new_weight = round(new_weight + self.config.bridge_hop_penalty, 3)
                src_tbl = ir.tables.get(edge.source_table)
                dst_tbl = ir.tables.get(edge.target_table)
                if (
                    src_tbl is not None
                    and dst_tbl is not None
                    and src_tbl.table_role == "fact"
                    and dst_tbl.table_role == "fact"
                ):
                    new_weight = max(new_weight, self.config.fact_to_fact_weight)
            if new_weight != edge.edge_weight:
                edge = edge.model_copy(update={"edge_weight": new_weight})
            adjusted_edges.append(edge)

        adjusted_edges.sort(
            key=lambda e: (-e.confidence, e.edge_weight, e.source_table, e.target_table, e.edge_name)
        )
        return RelationDiscoveryResult(
            inferred_pks=inferred_pks,
            bridge_tables=bridge_tables,
            edges=adjusted_edges,
            suppressed_edges=list(suppressed_edges.values()),
        )

    # ------------------------------------------------------------------
    # Stage 1: Single & Composite (NDV-Ordered) PK Detection
    # ------------------------------------------------------------------

    def _detect_primary_key(
        self,
        table: TableIR,
        is_live: bool,
        sample_provider: LiveSampleProvider | None,
    ) -> tuple[list[str], float]:
        if table.explicit_pks:
            return list(table.explicit_pks[0]), 1.0
        declared = [c.name for c in table.columns.values() if c.is_pk_declared]
        if declared:
            return declared, 1.0

        best_col: str | None = None
        best_score = 0.0
        table_stem = normalize_entity_stem(table.table_name)

        for col in table.columns.values():
            if col.type_family not in PK_ELIGIBLE_FAMILIES:
                continue
            if col.stats.avg_len is not None and col.stats.avg_len > 64:
                continue

            score = 0.0
            if col.is_unique_declared and not col.nullable:
                score = 1.0
            else:
                if is_live:
                    null_ok = (
                        col.stats.null_ratio is not None and col.stats.null_ratio == 0.0
                    ) or not col.nullable
                    row_est = col.stats.row_count_est or table.row_count_est
                    if null_ok and col.stats.ndv and row_est and row_est > 0:
                        if (col.stats.ndv / row_est) >= 0.99:
                            score += 0.65
                col_l = col.name.lower()
                col_stem = normalize_entity_stem(strip_key_suffix(col_l))
                lexical_pk = col_l in ("id", "uuid", "guid", "pk") or (
                    col_stem == table_stem and col_l.endswith(KEY_SUFFIXES)
                )
                if lexical_pk:
                    score += 0.35 if is_live else 0.65
                if col.is_indexed:
                    score += 0.15
                if not col.nullable:
                    score += 0.15

            score = min(1.0, round(score, 3))
            if score > best_score:
                best_score = score
                best_col = col.name

        if best_col and best_score >= self.config.pk_confidence_threshold:
            return [best_col], best_score

        # Explicit composite UNIQUE constraint (arity 2-3)
        for con in table.explicit_fks:
            if con.constraint_type == "UNIQUE" and 2 <= len(con.columns) <= 3:
                return list(con.columns), 0.98

        # Composite PK candidates ordered by descending NDV product
        key_like_cols = [
            c
            for c in table.columns.values()
            if not c.nullable
            and c.type_family in COMPOSITE_PK_ELIGIBLE_FAMILIES
            and (
                c.name.lower().endswith(KEY_SUFFIXES)
                or c.name.lower() in COMPOSITE_KEY_NAME_HINTS
            )
        ]

        if is_live and sample_provider is not None and len(key_like_cols) >= 2:
            for arity in (2, 3):
                combos = list(itertools.combinations(key_like_cols, arity))
                combos.sort(
                    key=lambda grp: (
                        -math.prod(max(1, c.stats.ndv or 1) for c in grp),
                        tuple(c.name.lower() for c in grp),
                    )
                )
                for combo in combos:
                    col_names = tuple(c.name for c in combo)
                    samples = sample_provider.get_column_sample(
                        table.fq_name, col_names, limit=1000
                    )
                    if samples and (len(set(samples)) / len(samples)) >= 0.995:
                        return list(col_names), 0.95

        # Bridge-table composite PK fallback (2-3 key cols + <= 3 non-key payload cols)
        id_cols = [
            c.name
            for c in key_like_cols
            if c.name.lower().endswith(("_id", "_uuid", "_no", "_num", "_code"))
        ]
        if 2 <= len(id_cols) <= 3 and (len(table.columns) - len(id_cols)) <= 3:
            return id_cols, 0.85

        return ([best_col], best_score) if (best_col and best_score >= 0.65) else ([], 0.0)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_table_lookup(tables: Sequence[TableIR]) -> dict[str, TableIR]:
        lookup: dict[str, TableIR] = {}
        for tbl in tables:
            lookup[tbl.fq_name.lower()] = tbl
            lookup.setdefault(tbl.table_name.lower(), tbl)
        return lookup

    @staticmethod
    def _resolve_table(name: str, lookup: dict[str, TableIR]) -> TableIR | None:
        key = name.strip().lower()
        return lookup.get(key) or lookup.get(key.split(".")[-1])

    @staticmethod
    def _get_col(table: TableIR, col_name: str) -> ColumnIR | None:
        if col_name in table.columns:
            return table.columns[col_name]
        low = col_name.lower()
        for cname, col in table.columns.items():
            if cname.lower() == low:
                return col
        return None

    @staticmethod
    def _index_mined_joins(
        mined_joins: Sequence[MinedJoinObservation],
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
        pk1 = {c.lower() for c in inferred_pks.get(t1.fq_name, [])}
        pk2 = {c.lower() for c in inferred_pks.get(t2.fq_name, [])}
        if pk2 and t2_cols == pk2 and t1_cols != pk1:
            return t1, t2, pairs
        if pk1 and t1_cols == pk1 and t2_cols != pk2:
            return t2, t1, [(b, a) for a, b in pairs]
        if (t1.row_count_est or 0) < (t2.row_count_est or 0):
            return t2, t1, [(b, a) for a, b in pairs]
        return t1, t2, pairs

    def _type_families_compatible(
        self, src_t: TableIR, dst_t: TableIR, pairs: Sequence[tuple[str, str]]
    ) -> bool:
        for sc, dc in pairs:
            c1 = self._get_col(src_t, sc)
            c2 = self._get_col(dst_t, dc)
            if c1 is None or c2 is None or c1.type_family != c2.type_family:
                return False
        return True

    def _type_exactness(
        self, src_t: TableIR, dst_t: TableIR, pairs: Sequence[tuple[str, str]]
    ) -> float:
        exact = 0
        for sc, dc in pairs:
            c1 = self._get_col(src_t, sc)
            c2 = self._get_col(dst_t, dc)
            if c1 is not None and c2 is not None and c1.raw_type.lower() == c2.raw_type.lower():
                exact += 1
        return 1.0 if exact == len(pairs) else 0.85

    @staticmethod
    def _pair_lexical_score(
        src_t: TableIR, dst_t: TableIR, pairs: Sequence[tuple[str, str]]
    ) -> tuple[float, str | None]:
        if len(pairs) == 1:
            return lexical_fk_affinity(pairs[0][0], dst_t, pairs[0][1])
        scores = [
            1.0
            if sc.lower() == dc.lower()
            else (0.90 if normalize_entity_stem(sc) == normalize_entity_stem(dc) else 0.70)
            for sc, dc in pairs
        ]
        return round(sum(scores) / len(scores), 3), None

    @staticmethod
    def _find_polymorphic_column_pairs(table: TableIR) -> list[tuple[ColumnIR, ColumnIR]]:
        by_name = {c.name.lower(): c for c in table.columns.values()}
        pairs: list[tuple[ColumnIR, ColumnIR]] = []
        for col in table.columns.values():
            lower = col.name.lower()
            if lower.endswith("_type") and col.type_family == TypeFamily.STRING:
                stem = lower[: -len("_type")]
                for id_suffix in ("_id", "_uuid", "_guid"):
                    partner = by_name.get(stem + id_suffix)
                    if partner is not None and partner.type_family in PK_ELIGIBLE_FAMILIES:
                        pairs.append((col, partner))
                        break
        return pairs

    @staticmethod
    def _collect_discriminator_values(type_col: ColumnIR) -> list[str]:
        vals: list[str] = []
        for ev in type_col.stats.enum_values:
            vals.append(ev.value)
        for sample in type_col.stats.sample_values:
            if isinstance(sample, str) and sample.strip():
                vals.append(sample.strip())
        seen: set[str] = set()
        out: list[str] = []
        for v in vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    @staticmethod
    def _has_unique_or_pk_constraint(table: TableIR, cols: Sequence[str]) -> bool:
        target = {c.lower() for c in cols}
        for pk in table.explicit_pks:
            if {c.lower() for c in pk} == target:
                return True
        for con in table.explicit_fks:
            if con.constraint_type in ("PRIMARY_KEY", "UNIQUE") and {
                c.lower() for c in con.columns
            } == target:
                return True
        return False

    def _detect_cardinality(
        self, src_t: TableIR, join_pairs: Sequence[tuple[str, str]]
    ) -> str:
        if len(join_pairs) == 1:
            col = self._get_col(src_t, join_pairs[0][0])
            if col is not None:
                if col.is_pk_declared or col.is_unique_declared:
                    return "1:1"
                row_est = col.stats.row_count_est or src_t.row_count_est
                if col.stats.ndv and row_est and row_est > 0:
                    if (col.stats.ndv / row_est) >= 0.99:
                        return "1:1"
        return "N:1"

    def _build_edge(
        self,
        *,
        src_table: TableIR,
        dst_table: TableIR,
        join_pairs: list[tuple[str, str]],
        source: EdgeSource,
        explicit_or_log: float,
        ind_score: float | None,
        lexical: float,
        type_exact: float,
        role_alias: str | None,
        predicate_clause: str | None,
        is_live: bool,
        explanation: str,
    ) -> RelationshipEdge:
        if source == EdgeSource.EXPLICIT:
            confidence = 1.0
        elif is_live and ind_score is not None:
            confidence = (
                0.40 * explicit_or_log
                + 0.30 * ind_score
                + 0.20 * lexical
                + 0.10 * type_exact
            )
            if (
                explicit_or_log == 0.0
                and ind_score >= self.config.ind_strong_threshold
                and lexical >= 0.88
            ):
                confidence = max(confidence, 0.91)
            if (
                source == EdgeSource.LOG_MINED
                and explicit_or_log >= 0.85
                and ind_score >= self.config.ind_strong_threshold
            ):
                confidence = max(confidence, 0.94)
            if source == EdgeSource.POLYMORPHIC and ind_score >= self.config.ind_strong_threshold:
                confidence = max(confidence, 0.91)
        else:
            confidence = 0.45 * explicit_or_log + 0.40 * lexical + 0.15 * type_exact

        confidence = round(min(1.0, max(0.0, confidence)), 3)

        if source == EdgeSource.EXPLICIT or confidence >= self.config.auto_active_threshold:
            gov_state = GovernanceState.ACTIVE
        elif confidence >= self.config.pending_review_threshold:
            gov_state = GovernanceState.PENDING_REVIEW
        else:
            gov_state = GovernanceState.REJECTED

        if source in (EdgeSource.MANUAL, EdgeSource.EXPLICIT):
            weight = 0.10
        elif source == EdgeSource.LOG_MINED:
            weight = 0.20
        elif source == EdgeSource.POLYMORPHIC:
            weight = 0.80
        elif confidence >= self.config.auto_active_threshold:
            weight = 0.50
        else:
            weight = 1.25

        cardinality = self._detect_cardinality(src_table, join_pairs)
        target_label = role_alias or dst_table.table_name
        edge_name = f"{src_table.table_name}_to_{target_label}"
        sorted_pair_str = "+".join(sorted(f"{sc.lower()}={dc.lower()}" for sc, dc in join_pairs))
        sig_seed = f"{src_table.fq_name.lower()}|{sorted_pair_str}->{dst_table.fq_name.lower()}|{(predicate_clause or '').lower()}"
        edge_id = hashlib.sha1(sig_seed.encode("utf-8")).hexdigest()[:12]

        return RelationshipEdge(
            edge_id=edge_id,
            edge_name=edge_name,
            source_table=src_table.fq_name,
            target_table=dst_table.fq_name,
            join_pairs=[JoinPair(src_col=sc, dst_col=dc) for sc, dc in join_pairs],
            cardinality=cardinality,  # type: ignore[arg-type]
            role_alias=role_alias,
            predicate_clause=predicate_clause,
            source=source,
            confidence=confidence,
            governance_state=gov_state,
            edge_weight=weight,
            evidence_breakdown={
                "explicit_or_log": round(explicit_or_log, 3),
                "ind_score": round(ind_score, 3) if ind_score is not None else None,
                "lexical_affinity": round(lexical, 3),
                "type_exactness": round(type_exact, 3),
                "explanation": explanation,
            },
        )

    @staticmethod
    def _classify_bridge_tables(
        ir: CanonicalSchemaIR,
        edges: Sequence[RelationshipEdge],
        inferred_pks: dict[str, list[str]],
    ) -> list[str]:
        outgoing_by_table: dict[str, list[RelationshipEdge]] = {}
        for e in edges:
            if (
                e.governance_state in (GovernanceState.ACTIVE, GovernanceState.PENDING_REVIEW)
                and e.cardinality == "N:1"
                and e.source_table != e.target_table
            ):
                outgoing_by_table.setdefault(e.source_table, []).append(e)

        bridges: list[str] = []
        for tbl in ir.tables.values():
            out_edges = outgoing_by_table.get(tbl.fq_name, [])
            distinct_targets = {e.target_table for e in out_edges}
            if len(distinct_targets) < 2:
                continue
            fk_cols = {p.src_col.lower() for e in out_edges for p in e.join_pairs}
            pk_cols = {c.lower() for c in inferred_pks.get(tbl.fq_name, [])}
            non_key_count = len([c for c in tbl.columns if c.lower() not in fk_cols])
            if len(fk_cols) >= 2 and non_key_count <= 3 and (not pk_cols or pk_cols.issubset(fk_cols)):
                tbl.table_role = "bridge"
                bridges.append(tbl.fq_name)
        return sorted(bridges)

    @staticmethod
    def _explain_inferred(
        src_col: str,
        dst_short: str,
        lex: float,
        ind: float | None,
        role_alias: str | None,
    ) -> str:
        parts = [f"Lexical affinity {lex:.2f} ({src_col} -> {dst_short})"]
        if role_alias:
            parts.append(f"role_alias='{role_alias}'")
        if ind is not None:
            parts.append(f"Bloom IND {ind * 100:.1f}%")
        return "; ".join(parts) + "."


__all__ = [
    "DiscoveryConfig",
    "RelationDiscoveryResult",
    "RelationDiscoveryEngine",
    "ensure_canonical_ir",
]
