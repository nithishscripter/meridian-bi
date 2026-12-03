"""4-Channel Dimension-Safe Hybrid Retrieval Engine & Zero-Downtime Shadow Re-Indexer.

Implements docs/03-SEMANTIC-AND-CONTEXT.md §2.3:
  Channel 1: Dimension-safe per-model vector cosine similarity (``halfvec(D)`` partial HNSW
             DDL + atomic zero-downtime ``shadow_reindex`` across arbitrary dimensions).
  Channel 2: Okapi BM25 + exact synonym match boosting over structured Retrieval Cards.
  Channel 3: ``pg_trgm``-compatible trigram literal grounding over ``enum_value_index``
             (auto-ingested from Layer 1 ``ColumnStats.enum_values`` or explicit tuples).
  Channel 4: Dedicated Golden SQL retrieval (``cosine >= 0.75`` when embeddings active,
             with exact/BM25 lexical fallback when the embedding service is degraded).
  - RRF fusion + optional pluggable cross-encoder reranker hook.
  - Strict tenant isolation keyed by ``TenantContext.tenant_id``.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.models.registry import EmbeddingProvider
from meridian_bi.schema_ir.models import CanonicalSchemaIR
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantic_layer.compiler import CompiledLayer3Artifact, SemanticRetrievalCard


class DimensionMismatchError(ValueError):
    """Raised when vector dimensionality does not match the active model namespace."""


class RetrievalHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card: SemanticRetrievalCard
    rrf_score: float = Field(..., ge=0.0)
    vector_score: float | None = None
    bm25_score: float = 0.0
    synonym_boost: float = 0.0
    rerank_score: float | None = None


class EnumGroundMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_fqn: str = Field(..., min_length=1)
    column_name: str = Field(..., min_length=1)
    matched_value: str = Field(..., min_length=1)
    query_token: str = Field(..., min_length=1)
    trigram_similarity: float = Field(..., ge=0.0, le=1.0)
    row_freq: int = Field(default=0, ge=0)


class GoldenSQLHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    golden_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    sql: str = Field(..., min_length=1)
    dialect: str = Field(default="postgres", min_length=1)
    tables_used: list[str] = Field(default_factory=list)
    join_pins: list[str] = Field(default_factory=list)
    similarity: float = Field(..., ge=0.0)
    channel: str = "vector"


class FourChannelSearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    active_embedding_model: str | None = None
    degraded_mode: str | None = None
    hits: list[RetrievalHit] = Field(default_factory=list)
    enum_matches: list[EnumGroundMatch] = Field(default_factory=list)
    golden_sql_hits: list[GoldenSQLHit] = Field(default_factory=list)


RerankerFn = Callable[[str, list[tuple[str, str]]], dict[str, float]]

_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "by", "for", "of", "to", "in", "on", "at",
        "show", "me", "what", "is", "are", "was", "were", "total", "give", "list",
        "from", "with", "how", "many", "much", "all", "per", "last", "this",
    }
)


def _tokenize(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if len(t) > 1]


def _trigrams(text: str) -> set[str]:
    norm = f"  {text.strip().lower()} "
    if len(norm) < 3:
        return {norm}
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def trigram_similarity(a: str, b: str) -> float:
    """PostgreSQL ``pg_trgm``-compatible character trigram similarity."""
    ta = _trigrams(a)
    tb = _trigrams(b)
    if not ta or not tb:
        return 0.0
    union = len(ta | tb)
    return len(ta & tb) / union if union else 0.0


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise DimensionMismatchError(
            f"Vector dimension mismatch: query={len(a)} vs index={len(b)}."
        )
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _ModelVectorPartition:
    model_id: str
    dimensions: int
    card_vectors: dict[str, list[float]] = field(default_factory=dict)
    golden_vectors: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class _TenantBucket:
    cards: dict[str, SemanticRetrievalCard] = field(default_factory=dict)
    golden_cards: dict[str, SemanticRetrievalCard] = field(default_factory=dict)
    doc_tokens: dict[str, Counter[str]] = field(default_factory=dict)
    doc_lengths: dict[str, int] = field(default_factory=dict)
    df: Counter[str] = field(default_factory=Counter)
    golden_tokens: dict[str, Counter[str]] = field(default_factory=dict)
    active_model_id: str | None = None
    vector_partitions: dict[str, _ModelVectorPartition] = field(default_factory=dict)
    enum_values: list[tuple[str, str, str, int]] = field(default_factory=list)


class FourChannelHybridRetriever:
    """Tenant-isolated 4-channel hybrid retriever (pgvector + BM25 + pg_trgm + Golden SQL)."""

    def __init__(self, rrf_k: int = 60, golden_cosine_floor: float = 0.75) -> None:
        self.rrf_k = rrf_k
        self.golden_cosine_floor = golden_cosine_floor
        self._buckets: dict[str, _TenantBucket] = {}

    def _bucket(self, ctx: TenantContext) -> _TenantBucket:
        if ctx.tenant_id not in self._buckets:
            self._buckets[ctx.tenant_id] = _TenantBucket()
        return self._buckets[ctx.tenant_id]

    @staticmethod
    def build_partial_hnsw_ddl(model_id: str, dimensions: int) -> str:
        safe_slug = re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")[:40]
        return (
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_emb_{safe_slug}_{dimensions} "
            f"ON semantic_embeddings USING hnsw ((embedding_vec::halfvec({dimensions})) halfvec_cosine_ops) "
            f"WHERE embedding_model_id = '{model_id}' AND is_active = true;"
        )

    def index_compiled_artifact(
        self,
        ctx: TenantContext,
        artifact: CompiledLayer3Artifact,
        schema_ir: CanonicalSchemaIR | Any | None = None,
        provider: EmbeddingProvider | None = None,
    ) -> dict[str, int]:
        """Index Layer 3 RetrievalCards, Golden SQL cards, and Layer 1 enum values."""
        stats = self.index_cards(
            ctx,
            artifact.retrieval_cards,
            golden_cards=artifact.golden_sql_cards,
            provider=provider,
        )
        enum_count = 0
        if schema_ir is not None:
            from meridian_bi.relation_engine.discovery import ensure_canonical_ir

            ir = ensure_canonical_ir(schema_ir)
            denied = {c.lower() for c in artifact.pii_denied_columns}
            entries: list[tuple[str, str, str, int]] = []
            for fq_name, tbl in ir.tables.items():
                row_est = tbl.row_count_est or 100
                for cname, col in tbl.columns.items():
                    if f"{fq_name}.{cname}".lower() in denied:
                        continue
                    for ev in col.stats.enum_values:
                        freq = int((ev.frequency_ratio or 0.01) * row_est)
                        entries.append((fq_name, cname, ev.value, max(1, freq)))
            if entries:
                enum_count = self.index_enum_values(ctx, entries)
        stats["enum_values_indexed"] = enum_count
        return stats

    def index_cards(
        self,
        ctx: TenantContext,
        cards: Sequence[SemanticRetrievalCard],
        *,
        golden_cards: Sequence[SemanticRetrievalCard] | None = None,
        provider: EmbeddingProvider | None = None,
    ) -> dict[str, int]:
        bucket = self._bucket(ctx)
        bucket.cards.clear()
        bucket.golden_cards.clear()
        bucket.doc_tokens.clear()
        bucket.doc_lengths.clear()
        bucket.df.clear()
        bucket.golden_tokens.clear()

        for card in cards:
            bucket.cards[card.card_id] = card
            tokens = _tokenize(f"{card.name} {' '.join(card.synonyms)} {card.text}")
            counts = Counter(tokens)
            bucket.doc_tokens[card.card_id] = counts
            bucket.doc_lengths[card.card_id] = len(tokens)
            for term in counts:
                bucket.df[term] += 1

        for gcard in golden_cards or ():
            bucket.golden_cards[gcard.card_id] = gcard
            bucket.golden_tokens[gcard.card_id] = Counter(_tokenize(gcard.name))

        embedded_cards = 0
        embedded_goldens = 0
        if provider is not None and provider.health_check():
            partition = _ModelVectorPartition(
                model_id=provider.model_id,
                dimensions=provider.dimensions,
            )
            c_list = list(cards)
            if c_list:
                vecs = provider.embed_documents([c.text for c in c_list])
                for card, vec in zip(c_list, vecs):
                    if len(vec) != provider.dimensions:
                        raise DimensionMismatchError(
                            f"Provider '{provider.model_id}' emitted {len(vec)}d, expected {provider.dimensions}d."
                        )
                    partition.card_vectors[card.card_id] = list(vec)
                embedded_cards = len(vecs)

            g_list = list(golden_cards or ())
            if g_list:
                gvecs = provider.embed_documents([g.name for g in g_list])
                for gcard, vec in zip(g_list, gvecs):
                    if len(vec) != provider.dimensions:
                        raise DimensionMismatchError(
                            f"Provider '{provider.model_id}' emitted {len(vec)}d, expected {provider.dimensions}d."
                        )
                    partition.golden_vectors[gcard.card_id] = list(vec)
                embedded_goldens = len(gvecs)

            bucket.vector_partitions[provider.model_id] = partition
            bucket.active_model_id = provider.model_id

        return {
            "cards_indexed": len(bucket.cards),
            "golden_cards_indexed": len(bucket.golden_cards),
            "vectors_indexed": embedded_cards + embedded_goldens,
        }

    def shadow_reindex(
        self,
        ctx: TenantContext,
        new_provider: EmbeddingProvider,
        *,
        drop_previous: bool = True,
    ) -> dict[str, Any]:
        """Zero-downtime shadow re-index across arbitrary vector dimensions (e.g., 768d -> 1024d)."""
        bucket = self._bucket(ctx)
        old_model_id = bucket.active_model_id
        c_list = list(bucket.cards.values())
        g_list = list(bucket.golden_cards.values())

        shadow = _ModelVectorPartition(
            model_id=new_provider.model_id,
            dimensions=new_provider.dimensions,
        )
        if c_list:
            vecs = new_provider.embed_documents([c.text for c in c_list])
            for card, vec in zip(c_list, vecs):
                if len(vec) != new_provider.dimensions:
                    raise DimensionMismatchError(
                        f"Shadow provider '{new_provider.model_id}' emitted {len(vec)}d, "
                        f"expected {new_provider.dimensions}d."
                    )
                shadow.card_vectors[card.card_id] = list(vec)
        if g_list:
            gvecs = new_provider.embed_documents([g.name for g in g_list])
            for gcard, vec in zip(g_list, gvecs):
                if len(vec) != new_provider.dimensions:
                    raise DimensionMismatchError(
                        f"Shadow provider '{new_provider.model_id}' emitted {len(vec)}d, "
                        f"expected {new_provider.dimensions}d."
                    )
                shadow.golden_vectors[gcard.card_id] = list(vec)

        bucket.vector_partitions[new_provider.model_id] = shadow
        bucket.active_model_id = new_provider.model_id
        if drop_previous and old_model_id and old_model_id != new_provider.model_id:
            bucket.vector_partitions.pop(old_model_id, None)

        return {
            "previous_model_id": old_model_id,
            "active_model_id": new_provider.model_id,
            "dimensions": new_provider.dimensions,
            "reindexed_cards": len(shadow.card_vectors) + len(shadow.golden_vectors),
            "hnsw_ddl": self.build_partial_hnsw_ddl(
                new_provider.model_id, new_provider.dimensions
            ),
        }

    def index_enum_values(
        self,
        ctx: TenantContext,
        entries: Sequence[tuple[str, str, str, int]],
    ) -> int:
        bucket = self._bucket(ctx)
        bucket.enum_values = list(entries)
        return len(bucket.enum_values)

    def ground_enum_values(
        self,
        ctx: TenantContext,
        query: str,
        *,
        min_similarity: float = 0.35,
        top_k: int = 10,
    ) -> list[EnumGroundMatch]:
        bucket = self._bucket(ctx)
        if not bucket.enum_values:
            return []
        raw_tokens = [t for t in _tokenize(query) if t not in _STOPWORDS and len(t) >= 3]
        candidates = list(raw_tokens)
        for i in range(len(raw_tokens) - 1):
            candidates.append(f"{raw_tokens[i]} {raw_tokens[i + 1]}")

        best_by_val: dict[tuple[str, str, str], EnumGroundMatch] = {}
        for tok in candidates:
            tok_l = tok.lower()
            for tbl, col, val, freq in bucket.enum_values:
                val_l = val.lower()
                if tok_l == val_l:
                    sim = 1.0
                elif len(tok_l) >= 4 and (
                    val_l.startswith(f"{tok_l} ") or f" {tok_l}" in val_l
                ):
                    # Prefix/token match (e.g., "apex" -> "Apex Corp") gets boosted trigram score
                    sim = max(trigram_similarity(tok_l, val_l), 0.72)
                else:
                    sim = trigram_similarity(tok_l, val_l)

                if sim >= min_similarity:
                    key = (tbl, col, val)
                    prev = best_by_val.get(key)
                    if prev is None or sim > prev.trigram_similarity:
                        best_by_val[key] = EnumGroundMatch(
                            table_fqn=tbl,
                            column_name=col,
                            matched_value=val,
                            query_token=tok,
                            trigram_similarity=round(sim, 4),
                            row_freq=freq,
                        )
        ranked = sorted(
            best_by_val.values(),
            key=lambda m: (-m.trigram_similarity, -m.row_freq, m.table_fqn, m.column_name, m.matched_value),
        )
        return ranked[:top_k]

    def search(
        self,
        ctx: TenantContext,
        query: str,
        *,
        provider: EmbeddingProvider | None = None,
        top_k: int = 10,
        golden_top_k: int = 4,
        reranker_fn: RerankerFn | None = None,
    ) -> FourChannelSearchResult:
        bucket = self._bucket(ctx)
        q_low = query.lower()

        # Channel 2: Okapi BM25 + Exact Synonym Boost
        bm25_map = self._bm25_scores(bucket, query)
        synonym_map = self._exact_synonym_boosts(bucket, q_low)

        # Channel 3: pg_trgm Enum Value Grounding
        enum_matches = self.ground_enum_values(ctx, query)

        # Channel 1 & Channel 4 (Vector): Dimension-safe cosine similarity
        vector_map: dict[str, float] = {}
        golden_hits: list[GoldenSQLHit] = []
        degraded_mode: str | None = None
        active_model = bucket.active_model_id
        q_vec: list[float] | None = None

        if provider is not None and active_model and active_model in bucket.vector_partitions:
            partition = bucket.vector_partitions[active_model]
            if provider.model_id == partition.model_id:
                try:
                    q_vec = list(provider.embed_query(query))
                    if len(q_vec) != partition.dimensions:
                        raise DimensionMismatchError(
                            f"Query embedding dim {len(q_vec)} != active index dim {partition.dimensions}."
                        )
                    for doc_id, d_vec in partition.card_vectors.items():
                        sim = _cosine(q_vec, d_vec)
                        if sim > 0.0:
                            vector_map[doc_id] = sim
                    for gid, g_vec in partition.golden_vectors.items():
                        gsim = _cosine(q_vec, g_vec)
                        if gsim >= self.golden_cosine_floor:
                            gcard = bucket.golden_cards[gid]
                            golden_hits.append(
                                GoldenSQLHit(
                                    golden_id=str(gcard.metadata.get("golden_id", gid)),
                                    question=gcard.name,
                                    sql=str(gcard.metadata.get("sql", "")),
                                    dialect=str(gcard.metadata.get("dialect", "postgres")),
                                    tables_used=list(gcard.tables),
                                    join_pins=list(gcard.join_pins),
                                    similarity=round(gsim, 4),
                                    channel="vector",
                                )
                            )
                except DimensionMismatchError:
                    raise
                except Exception:
                    degraded_mode = "lexical_fallback"
            else:
                degraded_mode = "lexical_fallback"
        elif provider is not None:
            degraded_mode = "lexical_fallback"

        # Channel 4 Lexical Fallback when embeddings unavailable or degraded
        if not golden_hits and bucket.golden_cards and (q_vec is None or degraded_mode is not None):
            golden_hits = self._lexical_golden_search(bucket, query)

        golden_hits.sort(key=lambda g: (-g.similarity, g.golden_id))

        # Reciprocal Rank Fusion over BM25 + Vector + Exact Synonym Channels
        bm25_ranked = [d for d, _ in sorted(bm25_map.items(), key=lambda kv: (-kv[1], kv[0]))]
        vec_ranked = [d for d, _ in sorted(vector_map.items(), key=lambda kv: (-kv[1], kv[0]))]
        syn_ranked = [d for d, _ in sorted(synonym_map.items(), key=lambda kv: (-kv[1], kv[0]))]

        rrf_scores: dict[str, float] = {}
        for rank, doc_id in enumerate(bm25_ranked, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, doc_id in enumerate(vec_ranked, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, doc_id in enumerate(syn_ranked, start=1):
            # Exact synonym hit adds strong deterministic boost, especially under lexical fallback
            weight = 1.2 if degraded_mode else 0.75
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + weight / (self.rrf_k + rank)

        candidate_ids = [
            d
            for d, _ in sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))[
                : max(top_k * 2, 20)
            ]
        ]

        rerank_map: dict[str, float] = {}
        if reranker_fn is not None and candidate_ids:
            pairs = [(cid, bucket.cards[cid].text) for cid in candidate_ids]
            rerank_map = reranker_fn(query, pairs)

        hits = [
            RetrievalHit(
                card=bucket.cards[cid],
                rrf_score=round(rrf_scores[cid], 6),
                vector_score=round(vector_map[cid], 6) if cid in vector_map else None,
                bm25_score=round(bm25_map.get(cid, 0.0), 6),
                synonym_boost=round(synonym_map.get(cid, 0.0), 4),
                rerank_score=round(rerank_map[cid], 6) if cid in rerank_map else None,
            )
            for cid in candidate_ids
        ]
        hits.sort(
            key=lambda h: (
                -(h.rerank_score if h.rerank_score is not None else 0.0),
                -h.rrf_score,
                h.card.card_id,
            )
        )

        return FourChannelSearchResult(
            tenant_id=ctx.tenant_id,
            active_embedding_model=active_model,
            degraded_mode=degraded_mode,
            hits=hits[:top_k],
            enum_matches=enum_matches,
            golden_sql_hits=golden_hits[:golden_top_k],
        )

    @staticmethod
    def _bm25_scores(bucket: _TenantBucket, query: str) -> dict[str, float]:
        q_tokens = _tokenize(query)
        n_docs = len(bucket.cards)
        if not q_tokens or n_docs == 0:
            return {}
        avgdl = sum(bucket.doc_lengths.values()) / max(1, n_docs)
        k1, b = 1.5, 0.75
        scores: dict[str, float] = {}
        for doc_id, tf_map in bucket.doc_tokens.items():
            dl = bucket.doc_lengths[doc_id]
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = bucket.df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scores[doc_id] = score
        return scores

    @staticmethod
    def _exact_synonym_boosts(bucket: _TenantBucket, query_lower: str) -> dict[str, float]:
        boosts: dict[str, float] = {}
        for cid, card in bucket.cards.items():
            terms = [card.name.lower(), *(s.lower() for s in card.synonyms)]
            best = 0.0
            for term in terms:
                if term and len(term) >= 3 and term in query_lower:
                    best = max(best, 1.0 if len(term.split()) >= 2 else 0.75)
            if best > 0.0:
                boosts[cid] = best
        return boosts

    @staticmethod
    def _lexical_golden_search(bucket: _TenantBucket, query: str) -> list[GoldenSQLHit]:
        q_tokens = {t for t in _tokenize(query) if t not in _STOPWORDS}
        if not q_tokens:
            return []
        hits: list[GoldenSQLHit] = []
        for gid, gcard in bucket.golden_cards.items():
            g_tokens = {t for t in bucket.golden_tokens.get(gid, ()) if t not in _STOPWORDS}
            if not g_tokens:
                continue
            overlap = len(q_tokens & g_tokens) / len(q_tokens | g_tokens)
            if overlap >= 0.45:
                hits.append(
                    GoldenSQLHit(
                        golden_id=str(gcard.metadata.get("golden_id", gid)),
                        question=gcard.name,
                        sql=str(gcard.metadata.get("sql", "")),
                        dialect=str(gcard.metadata.get("dialect", "postgres")),
                        tables_used=list(gcard.tables),
                        join_pins=list(gcard.join_pins),
                        similarity=round(overlap, 4),
                        channel="lexical_fallback",
                    )
                )
        return hits


__all__ = [
    "DimensionMismatchError",
    "RetrievalHit",
    "EnumGroundMatch",
    "GoldenSQLHit",
    "FourChannelSearchResult",
    "RerankerFn",
    "trigram_similarity",
    "FourChannelHybridRetriever",
]
