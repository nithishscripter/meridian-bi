"""Stage 3 deterministic Inclusion Dependency (IND) verification,
O(1) Min/Max range containment rejection, SHA-256 Bloom Filter,
and Anti-Triviality guard (max <= 50 & lexical < 0.30).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Protocol, Sequence

from meridian_bi.schema_ir.models import ColumnIR, TableIR, TypeFamily


class BloomFilter:
    """Memory-efficient deterministic Bloom Filter using SHA-256 double hashing."""

    def __init__(self, expected_items: int, false_positive_rate: float = 0.01) -> None:
        n = max(16, expected_items)
        p = min(max(false_positive_rate, 1e-6), 0.25)
        self.bit_size = max(64, int(-(n * math.log(p)) / (math.log(2) ** 2)))
        self.hash_count = max(2, min(12, int((self.bit_size / n) * math.log(2))))
        self._bits = bytearray((self.bit_size + 7) // 8)
        self.count = 0

    @staticmethod
    def _canonicalize_item(item: Any) -> bytes:
        if isinstance(item, tuple):
            return ("|".join("" if v is None else str(v) for v in item)).encode("utf-8")
        return str(item).encode("utf-8")

    def _hashes(self, item: Any) -> tuple[int, int]:
        digest = hashlib.sha256(self._canonicalize_item(item)).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1  # Odd step guarantees full cycle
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

    def inclusion_ratio(self, samples: Sequence[Any]) -> float:
        non_null = [
            s
            for s in samples
            if s is not None and (not isinstance(s, tuple) or all(v is not None for v in s))
        ]
        if not non_null:
            return 0.0
        hits = sum(1 for s in non_null if s in self)
        return hits / len(non_null)


class LiveSampleProvider(Protocol):
    """Supplies stratified distinct non-null column/tuple samples for Stage 3 IND testing."""

    def get_column_sample(
        self,
        table_fqn: str,
        columns: tuple[str, ...],
        predicate: tuple[str, str] | None = None,
        limit: int = 1000,
    ) -> list[Any]:
        ...

    def get_pk_bloom_or_set(
        self,
        table_fqn: str,
        pk_columns: tuple[str, ...],
    ) -> BloomFilter | None:
        ...


def check_range_containment(src_col: ColumnIR, dst_col: ColumnIR) -> bool:
    """O(1) Min/Max range containment rejection for numeric and comparable ordered columns.

    Immediately rejects candidate pairs where ``fk.min < pk.min`` or ``fk.max > pk.max``.
    """
    smin, smax = src_col.stats.min_val, src_col.stats.max_val
    dmin, dmax = dst_col.stats.min_val, dst_col.stats.max_val
    if smin is not None and dmin is not None:
        try:
            if smin < dmin:
                return False
        except TypeError:
            pass
    if smax is not None and dmax is not None:
        try:
            if smax > dmax:
                return False
        except TypeError:
            pass
    return True


def check_composite_range_containment(
    src_table: TableIR,
    dst_table: TableIR,
    join_pairs: Sequence[tuple[str, str]],
) -> bool:
    """Verify O(1) min/max containment across every column pair of a single or composite FK."""
    for sc, dc in join_pairs:
        c_src = src_table.columns.get(sc)
        c_dst = dst_table.columns.get(dc)
        if c_src is None or c_dst is None:
            return False
        if not check_range_containment(c_src, c_dst):
            return False
    return True


def fails_anti_triviality_guard(
    src_col: ColumnIR,
    lexical_score: float,
    *,
    max_int_ceiling: int = 50,
    min_lexical_threshold: float = 0.30,
) -> bool:
    """Reject small-integer coincidences (e.g. ``quantity`` matching ``countries.id`` over 1..10).

    Per docs/02-DETERMINISTIC-ENGINE.md §2 Stage 3:
      Reject whenever ``src_col.type_family == INT`` AND ``max <= 50``
      AND ``lexical_affinity < 0.30``.
    """
    if src_col.type_family != TypeFamily.INT:
        return False
    smax = src_col.stats.max_val
    if smax is None and src_col.stats.sample_values:
        numeric_vals = [v for v in src_col.stats.sample_values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if numeric_vals:
            smax = max(numeric_vals)
    if (
        isinstance(smax, (int, float))
        and not isinstance(smax, bool)
        and smax <= max_int_ceiling
        and lexical_score < min_lexical_threshold
    ):
        return True
    return False


def verify_inclusion_dependency(
    src_table: TableIR,
    dst_table: TableIR,
    join_pairs: Sequence[tuple[str, str]],
    *,
    sample_provider: LiveSampleProvider | None,
    bloom_cache: dict[tuple[str, tuple[str, ...]], BloomFilter | None],
    predicate_tuple: tuple[str, str] | None = None,
    sample_limit: int = 1000,
) -> float | None:
    """Compute stratified sample inclusion ratio ``|S ∩ PK| / |S|`` via Bloom Filter."""
    dst_cols = tuple(dc for _, dc in join_pairs)
    src_cols = tuple(sc for sc, _ in join_pairs)
    cache_key = (dst_table.fq_name, dst_cols)

    if cache_key in bloom_cache:
        bloom = bloom_cache[cache_key]
    else:
        bloom = None
        if sample_provider is not None:
            bloom = sample_provider.get_pk_bloom_or_set(dst_table.fq_name, dst_cols)
        elif len(dst_cols) == 1:
            dst_col = dst_table.columns.get(dst_cols[0])
            if dst_col and dst_col.stats.sample_values:
                bloom = BloomFilter(max(len(dst_col.stats.sample_values), 64))
                for val in dst_col.stats.sample_values:
                    if val is not None:
                        bloom.add(val)
        bloom_cache[cache_key] = bloom

    if bloom is None:
        return None

    if sample_provider is not None:
        samples = sample_provider.get_column_sample(
            src_table.fq_name,
            src_cols,
            predicate=predicate_tuple,
            limit=sample_limit,
        )
    elif len(src_cols) == 1:
        src_col = src_table.columns.get(src_cols[0])
        samples = list(src_col.stats.sample_values) if src_col else []
    else:
        samples = []

    if not samples:
        return None
    return round(bloom.inclusion_ratio(samples), 4)


__all__ = [
    "BloomFilter",
    "LiveSampleProvider",
    "check_range_containment",
    "check_composite_range_containment",
    "fails_anti_triviality_guard",
    "verify_inclusion_dependency",
]
