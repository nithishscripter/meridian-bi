"""Hardened deterministic PK/FK, composite, role-playing, and polymorphic relation discovery."""

from meridian_bi.relation_engine.discovery import (
    DiscoveryConfig,
    RelationDiscoveryEngine,
    RelationDiscoveryResult,
    ensure_canonical_ir,
)
from meridian_bi.relation_engine.ind_verifier import (
    BloomFilter,
    LiveSampleProvider,
    check_composite_range_containment,
    check_range_containment,
    fails_anti_triviality_guard,
    verify_inclusion_dependency,
)
from meridian_bi.relation_engine.lexical import (
    ABBREVIATION_MAP,
    ROLE_PLAYING_PREFIXES,
    align_composite_fk_columns,
    lexical_fk_affinity,
    normalize_entity_stem,
    strip_key_suffix,
    strip_role_prefix,
    strip_sti_namespace,
)

__all__ = [
    "ABBREVIATION_MAP",
    "ROLE_PLAYING_PREFIXES",
    "BloomFilter",
    "DiscoveryConfig",
    "LiveSampleProvider",
    "RelationDiscoveryEngine",
    "RelationDiscoveryResult",
    "align_composite_fk_columns",
    "check_composite_range_containment",
    "check_range_containment",
    "ensure_canonical_ir",
    "fails_anti_triviality_guard",
    "lexical_fk_affinity",
    "normalize_entity_stem",
    "strip_key_suffix",
    "strip_role_prefix",
    "strip_sti_namespace",
    "verify_inclusion_dependency",
]
