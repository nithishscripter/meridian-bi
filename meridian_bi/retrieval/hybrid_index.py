"""Dimension-Safe Hybrid Retrieval Engine & Zero-Downtime Shadow Re-Indexer (M2.3).

Combines three complementary retrieval signals per tenant:
  1. Dense Vector Cosine Similarity (model-versioned & dimension-safe, supporting
     seamless zero-downtime shadow re-indexing across differing vector dimensions
     e.g., 768d -> 1024d -> 1536d).
  2. Okapi BM25 Lexical Scoring over semantic card text & synonyms.
  3. Character Trigram Similarity (`pg_trgm`-compatible) for literal enum value
     grounding against customer database values.
  4. Reciprocal Rank Fusion (RRF) + optional pluggable cross-encoder reranker.
  5. Automatic graceful degradation to BM25 + trigram retrieval if the embedding
     service is unavailable.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

from meridian_bi.models.registry import EmbeddingProvider
from meridian_bi.security.isolation import TenantContext
from meridian_bi.semantics.composable_mdl import RetrievalCard


class DimensionMismatchError(ValueError):
    """Raised when a query vector's dimensionality does not match the active model namespace."""


@dataclass(frozen=True)
class RetrievalHit:
    card: RetrievalCard
    rrf_score: float
    vector_score: Optional[float] = None
    bm25_score: float = 0.0
    rerank_score: Optional[float] = None


@dataclass(frozen=True)
class EnumGroundMatch:
    table_fqn: str
    column_name: str
    matched_value: str
    query_token: str
    trigram_similarity: float
    row_freq: int = 0


@dataclass(frozen=True)
class HybridSearchResult:
    tenant_id: str
    active_embedding_model: Optional[str]
    degraded_mode: Optional[str]  # None or "lexical_fallback"
    hits: tuple[RetrievalHit, ...]
    enum_matches: tuple[EnumGroundMatch, ...]


# Optional cross-encoder reranker: (query, [(card_id, card_text)]) -> {card_id: relevance_score}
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
    """PostgreSQL `pg_trgm` compatible trigram similarity."""
    ta = _trigrams(a)
    tb = _trigrams(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise DimensionMismatchError(f"Vector dimension mismatch: query={len(a)} vs index={len(b)}.")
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
    vectors: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class _TenantIndexBucket:
    cards: dict[str, RetrievalCard] = field(default_factory=dict)
    doc_tokens: dict[str, Counter[str]] = field(default_factory=dict)
    doc_lengths: dict[str, int] = field(default_factory=dict)
    df: Counter[str] = field(default_factory=Counter)
    active_model_id: Optional[str] = None
    # model_id -> _ModelVectorPartition
    vector_partitions: dict[str, _ModelVectorPartition] = field(default_factory=dict)
    # list of (table_fqn, column_name, value_text, row_freq)
    enum_values: list[tuple[str, str, str, int]] = field(default_factory=list)


class TenantHybridRetriever:
    """Tenant-isolated, dimension-safe Hybrid Retriever with zero-downtime shadow re-index."""

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self._buckets: dict[str, _TenantIndexBucket] = {}

    def _bucket(self, ctx: TenantContext) -> _TenantIndexBucket:
        if ctx.tenant_id not in self._buckets:
            self._buckets[ctx.tenant_id] = _TenantIndexBucket()
        return self._buckets[ctx.tenant_id]

    @staticmethod
    def build_partial_hnsw_ddl(model_id: str, dimensions: int) -> str:
        """Emits PostgreSQL 16 dimension-safe partial `halfvec(D)` HNSW index DDL."""
        safe_slug = re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")[:40]
        return (
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_emb_{safe_slug}_{dimensions} "
            f"ON semantic_embeddings USING hnsw ((embedding_vec::halfvec({dimensions})) halfvec_cosine_ops) "
            f"WHERE embedding_model_id = '{model_id}' AND is_active = true;"
        )

    def index_cards(
        self,
        ctx: TenantContext,
        cards: list[RetrievalCard],
        provider: Optional[EmbeddingProvider] = None,
    ) -> dict[str, int]:
        bucket = self._bucket(ctx)
        bucket.cards.clear()
        bucket.doc_tokens.clear()
        bucket.doc_lengths.clear()
        bucket.df.clear()

        for card in cards:
            bucket.cards[card.card_id] = card
            tokens = _tokenize(f"{card.name} {' '.join(card.synonyms)} {card.text}")
            counts = Counter(tokens)
            bucket.doc_tokens[card.card_id] = counts
            bucket.doc_lengths[card.card_id] = len(tokens)
            for term in counts:
                bucket.df[term] += 1

        embedded_count = 0
        if provider is not None and provider.health_check():
            texts = [c.text for c in cards]
            vecs = provider.embed_documents(texts) if texts else []
            partition = _ModelVectorPartition(model_id=provider.model_id, dimensions=provider.dimensions)
            for card, vec in zip(cards, vecs):
                if len(vec) != provider.dimensions:
                    raise DimensionMismatchError(
                        f"Provider '{provider.model_id}' returned {len(vec)}d vector, expected {provider.dimensions}d."
                    )
                partition.vectors[card.card_id] = vec
            bucket.vector_partitions[provider.model_id] = partition
            bucket.active_model_id = provider.model_id
            embedded_count = len(vecs)

        return {"cards_indexed": len(cards), "vectors_indexed": embedded_count}

    def shadow_reindex(
        self,
        ctx: TenantContext,
        new_provider: EmbeddingProvider,
        drop_previous: bool = True,
    ) -> dict[str, object]:
        """Zero-downtime shadow re-index across arbitrary embedding dimensions.

        1. Builds a complete shadow partition under `(tenant_id, new_provider.model_id, new_dim)`
           while the old model remains active for concurrent queries.
        2. Atomically swaps `active_model_id` once every card is embedded and verified.
        3. Optionally garbage-collects the superseded model partition.
        """
        bucket = self._bucket(ctx)
        old_model_id = bucket.active_model_id
        cards = list(bucket.cards.values())
        vecs = new_provider.embed_documents([c.text for c in cards]) if cards else []

        shadow = _ModelVectorPartition(model_id=new_provider.model_id, dimensions=new_provider.dimensions)
        for card, vec in zip(cards, vecs):
            if len(vec) != new_provider.dimensions:
                raise DimensionMismatchError(
                    f"Shadow provider '{new_provider.model_id}' emitted {len(vec)}d, expected {new_provider.dimensions}d."
                )
            shadow.vectors[card.card_id] = vec

        # Publish shadow partition, then atomic pointer swap
        bucket.vector_partitions[new_provider.model_id] = shadow
        bucket.active_model_id = new_provider.model_id
        if drop_previous and old_model_id and old_model_id != new_provider.model_id:
            bucket.vector_partitions.pop(old_model_id, None)

        return {
            "previous_model_id": old_model_id,
            "active_model_id": new_provider.model_id,
            "dimensions": new_provider.dimensions,
            "reindexed_cards": len(vecs),
            "hnsw_ddl": self.build_partial_hnsw_ddl(new_provider.model_id, new_provider.dimensions),
        }

    def index_enum_values(
        self,
        ctx: TenantContext,
        entries: list[tuple[str, str, str, int]],
    ) -> int:
        """Indexes `(table_fqn, column_name, value_text, row_freq)` for trigram grounding."""
        bucket = self._bucket(ctx)
        bucket.enum_values = list(entries)
        return len(bucket.enum_values)

    def _bm25_scores(self, bucket: _TenantIndexBucket, query: str) -> dict[str, float]:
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

    def ground_enum_values(
        self,
        ctx: TenantContext,
        query: str,
        min_similarity: float = 0.38,
        top_k: int = 8,
    ) -> list[EnumGroundMatch]:
        bucket = self._bucket(ctx)
        if not bucket.enum_values:
            return []
        raw_tokens = [t for t in _tokenize(query) if t not in _STOPWORDS and len(t) >= 3]
        # Also test adjacent bigrams (e.g. "apple inc", "new york")
        candidates = list(raw_tokens)
        for i in range(len(raw_tokens) - 1):
            candidates.append(f"{raw_tokens[i]} {raw_tokens[i + 1]}")

        best_by_val: dict[tuple[str, str, str], EnumGroundMatch] = {}
        for tok in candidates:
            for tbl, col, val, freq in bucket.enum_values:
                sim = 1.0 if tok.lower() == val.lower() else trigram_similarity(tok, val)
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
            key=lambda m: (-m.trigram_similarity, -m.row_freq, m.table_fqn, m.column_name),
        )
        return ranked[:top_k]

    def search(
        self,
        ctx: TenantContext,
        query: str,
        provider: Optional[EmbeddingProvider] = None,
        top_k: int = 10,
        reranker_fn: Optional[RerankerFn] = None,
    ) -> HybridSearchResult:
        bucket = self._bucket(ctx)
        bm25_map = self._bm25_scores(bucket, query)
        enum_matches = self.ground_enum_values(ctx, query)

        vector_map: dict[str, float] = {}
        degraded_mode: Optional[str] = None
        active_model = bucket.active_model_id

        if provider is not None and active_model and active_model in bucket.vector_partitions:
            partition = bucket.vector_partitions[active_model]
            if provider.model_id == partition.model_id:
                try:
                    q_vec = provider.embed_query(query)
                    if len(q_vec) != partition.dimensions:
                        raise DimensionMismatchError(
                            f"Query embedding dim {len(q_vec)} != active index dim {partition.dimensions}."
                        )
                    for doc_id, d_vec in partition.vectors.items():
                        sim = _cosine(q_vec, d_vec)
                        if sim > 0.0:
                            vector_map[doc_id] = sim
                except DimensionMismatchError:
                    raise
                except Exception:
                    # Graceful degradation: keep serving via BM25 + trigram
                    degraded_mode = "lexical_fallback"
            else:
                degraded_mode = "lexical_fallback"
        elif provider is not None:
            degraded_mode = "lexical_fallback"

        # Reciprocal Rank Fusion (RRF)
        bm25_ranked = [d for d, _ in sorted(bm25_map.items(), key=lambda kv: (-kv[1], kv[0]))]
        vec_ranked = [d for d, _ in sorted(vector_map.items(), key=lambda kv: (-kv[1], kv[0]))]

        rrf_scores: dict[str, float] = {}
        for rank, doc_id in enumerate(bm25_ranked, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, doc_id in enumerate(vec_ranked, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        candidate_ids = [d for d, _ in sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(top_k * 2, 15)]]

        rerank_map: dict[str, float] = {}
        if reranker_fn is not None and candidate_ids:
            pairs = [(cid, bucket.cards[cid].text) for cid in candidate_ids]
            rerank_map = reranker_fn(query, pairs)

        hits: list[RetrievalHit] = []
        for cid in candidate_ids:
            hits.append(
                RetrievalHit(
                    card=bucket.cards[cid],
                    rrf_score=round(rrf_scores[cid], 6),
                    vector_score=round(vector_map[cid], 6) if cid in vector_map else None,
                    bm25_score=round(bm25_map.get(cid, 0.0), 6),
                    rerank_score=round(rerank_map[cid], 6) if cid in rerank_map else None,
                )
            )

        hits.sort(
            key=lambda h: (
                -(h.rerank_score if h.rerank_score is not None else 0.0),
                -h.rrf_score,
                h.card.card_id,
            )
        )
        return HybridSearchResult(
            tenant_id=ctx.tenant_id,
            active_embedding_model=active_model,
            degraded_mode=degraded_mode,
            hits=tuple(hits[:top_k]),
            enum_matches=tuple(enum_matches),
        )
