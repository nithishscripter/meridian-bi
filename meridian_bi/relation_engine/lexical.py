"""Deterministic lexical normalization, role-playing prefix stripping,
polymorphic discriminator parsing, and composite FK alignment.
"""

from __future__ import annotations

import re
from typing import Sequence

from meridian_bi.schema_ir.models import ColumnIR, TableIR, TypeFamily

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
    "comp": "company",
    "co": "company",
    "fy": "fiscal_year",
    "num": "number",
    "no": "number",
    "dt": "date",
    "ts": "timestamp",
    "catg": "category",
    "ship": "shipping",
    "bill": "billing",
    "orig": "original",
    "dest": "destination",
    "src": "source",
    "tgt": "target",
    "sub": "subscription",
    "pmt": "payment",
    "wh": "warehouse",
}

ROLE_PLAYING_PREFIXES: tuple[str, ...] = (
    "created_by_",
    "updated_by_",
    "modified_by_",
    "approved_by_",
    "assigned_to_",
    "reviewed_by_",
    "billing_",
    "shipping_",
    "delivery_",
    "invoice_",
    "primary_",
    "secondary_",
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
    "supervisor_",
    "bill_",
    "ship_",
    "orig_",
    "dest_",
)

CANONICAL_ROLE_PREFIX_MAP: dict[str, str] = {
    "bill": "billing",
    "ship": "shipping",
    "orig": "original",
    "dest": "destination",
}

USER_ROLE_PREFIXES: frozenset[str] = frozenset(
    {
        "created_by",
        "updated_by",
        "modified_by",
        "approved_by",
        "assigned_to",
        "reviewed_by",
        "owner",
        "manager",
        "supervisor",
    }
)

USER_TABLE_STEMS: frozenset[str] = frozenset(
    {"user", "employee", "account", "member", "person", "staff", "agent"}
)

SELF_REF_ROLE_PREFIXES: frozenset[str] = frozenset(
    {"parent", "manager", "supervisor", "original"}
)

KEY_SUFFIXES: tuple[str, ...] = (
    "_id",
    "_uuid",
    "_guid",
    "_key",
    "_code",
    "_no",
    "_num",
    "_number",
    "_pk",
)

GENERIC_KEY_NAMES: frozenset[str] = frozenset({"id", "uuid", "guid", "code", "key", "pk"})


def strip_sti_namespace(raw_discriminator: str) -> str:
    """Normalize polymorphic discriminator literals like 'App\\\\Models\\\\Order' or 'Billing::Invoice'."""
    cleaned = raw_discriminator.strip()
    for sep in ("\\", "::", ".", "/"):
        if sep in cleaned:
            cleaned = cleaned.rsplit(sep, 1)[-1]
    return cleaned


def split_identifier_tokens(name: str) -> list[str]:
    """Split snake_case, kebab-case, and camelCase identifiers into normalized tokens."""
    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    step2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", step1)
    raw_tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", step2) if t]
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


def strip_role_prefix(col_name: str) -> tuple[str | None, str]:
    """Return ``(canonical_role_prefix, remainder)`` if column starts with a role prefix."""
    lower = col_name.lower()
    # Exact bare user-role columns like `created_by`, `updated_by`, `approved_by`, `assigned_to`
    if lower in USER_ROLE_PREFIXES:
        return lower, "id"
    for prefix in ROLE_PLAYING_PREFIXES:
        if lower.startswith(prefix) and len(lower) > len(prefix):
            raw_role = prefix.rstrip("_")
            canon_role = CANONICAL_ROLE_PREFIX_MAP.get(raw_role, raw_role)
            return canon_role, lower[len(prefix) :]
    return None, lower


def strip_key_suffix(col_name: str) -> str:
    lower = col_name.lower()
    for suffix in KEY_SUFFIXES:
        if lower.endswith(suffix) and len(lower) > len(suffix):
            return lower[: -len(suffix)]
    return lower


def lexical_fk_affinity(
    src_col: str,
    dst_table: TableIR,
    dst_pk_col: str,
    *,
    is_self_ref: bool = False,
) -> tuple[float, str | None]:
    """Compute deterministic lexical FK affinity in ``[0.0, 1.0]`` plus optional ``role_alias``."""
    dst_stem = normalize_entity_stem(dst_table.table_name)
    dst_pk_lower = dst_pk_col.lower()
    src_lower = src_col.lower()

    role_prefix, remainder = strip_role_prefix(src_lower)
    rem_stem = normalize_entity_stem(strip_key_suffix(remainder))
    full_stem = normalize_entity_stem(strip_key_suffix(src_lower))

    role_alias: str | None = f"{role_prefix}_{dst_stem}" if role_prefix else None

    if is_self_ref:
        # Self-joins require an explicit hierarchical/role prefix and distinct column name
        if src_lower == dst_pk_lower or role_prefix not in SELF_REF_ROLE_PREFIXES:
            return 0.0, None
        if remainder in GENERIC_KEY_NAMES or rem_stem == dst_stem or remainder == dst_pk_lower:
            return 0.90, role_alias
        return 0.0, None

    # 1. Exact <table_singular>_id / _uuid / _code match
    if full_stem == dst_stem and src_lower.endswith(KEY_SUFFIXES):
        return 0.96, None

    # 2. Role-playing match: billing_address_id / shipping_addr_id -> addresses.id
    if role_prefix and rem_stem == dst_stem and remainder.endswith(KEY_SUFFIXES):
        return 0.92, role_alias

    # 3. User-actor role match: created_by / created_by_id / owner_id -> users.id
    if (
        role_prefix in USER_ROLE_PREFIXES
        and remainder in GENERIC_KEY_NAMES
        and dst_stem in USER_TABLE_STEMS
    ):
        return 0.88, role_alias

    # 4. Same explicit non-generic key name across tables: orders.account_id -> accounts.account_id
    if src_lower == dst_pk_lower and src_lower not in GENERIC_KEY_NAMES:
        return 0.98, None

    # 5. Abbreviation-normalized full key match: order_items.ord_num -> orders.order_number
    if (
        normalize_entity_stem(src_lower) == normalize_entity_stem(dst_pk_lower)
        and src_lower not in GENERIC_KEY_NAMES
        and dst_pk_lower not in GENERIC_KEY_NAMES
    ):
        return 0.93, None

    # 6. Role-playing + matching destination PK name: refunds.original_order_id -> orders.order_id
    if role_prefix and (
        remainder == dst_pk_lower
        or (
            normalize_entity_stem(remainder) == normalize_entity_stem(dst_pk_lower)
            and remainder not in GENERIC_KEY_NAMES
        )
    ):
        return 0.90, role_alias

    # 7. Abbreviation-normalized token overlap (e.g., ws_uuid -> workspaces.uuid)
    src_tokens = {
        singularize_token(t)
        for t in split_identifier_tokens(strip_key_suffix(remainder))
    }
    dst_tokens = {
        singularize_token(t)
        for t in split_identifier_tokens(dst_table.table_name)
    }
    if src_tokens and dst_tokens:
        jaccard = len(src_tokens & dst_tokens) / len(src_tokens | dst_tokens)
        if jaccard >= 0.50 and remainder.endswith(KEY_SUFFIXES):
            return round(0.70 + 0.22 * jaccard, 3), (role_alias if role_prefix else None)

    return 0.0, None


def align_composite_fk_columns(
    src_table: TableIR,
    dst_table: TableIR,
    dst_pk_cols: Sequence[ColumnIR],
) -> tuple[list[tuple[str, str]], float, str | None] | None:
    """Align a 2-3 column composite PK on ``dst_table`` to type-compatible columns on ``src_table``.

    Supports:
      - Exact column-name matches (``company_code`` -> ``company_code``)
      - Abbreviation-normalized matches (``comp_code`` -> ``company_code``, ``ord_num`` -> ``order_num``)
      - Consistent role-prefixed matches (``orig_company_code, orig_order_num`` -> ``company_code, order_num``)

    Returns ``(join_pairs, avg_lexical_score, role_alias)`` or ``None`` if arity/type alignment fails.
    """
    if not (2 <= len(dst_pk_cols) <= 3):
        return None

    src_by_family: dict[TypeFamily, list[ColumnIR]] = {}
    for col in src_table.columns.values():
        src_by_family.setdefault(col.type_family, []).append(col)

    used_src: set[str] = set()
    matched_pairs: list[tuple[str, str]] = []
    pair_scores: list[float] = []
    detected_roles: set[str] = set()

    for pk_col in dst_pk_cols:
        candidates = [
            c for c in src_by_family.get(pk_col.type_family, ()) if c.name not in used_src
        ]
        if not candidates:
            return None

        pk_lower = pk_col.name.lower()
        pk_norm = normalize_entity_stem(pk_col.name)
        pk_tokens = set(split_identifier_tokens(pk_col.name))

        best_col: ColumnIR | None = None
        best_score = 0.0
        best_role: str | None = None

        for cand in candidates:
            c_lower = cand.name.lower()
            role_prefix, rem = strip_role_prefix(c_lower)

            score = 0.0
            role_hit: str | None = None
            if c_lower == pk_lower:
                score = 1.00
            elif normalize_entity_stem(c_lower) == pk_norm:
                score = 0.94
            elif role_prefix and (rem == pk_lower or normalize_entity_stem(rem) == pk_norm):
                score = 0.90
                role_hit = role_prefix
            else:
                # Token overlap for prefixed ERP keys like `order_company_code` -> `company_code`
                c_tokens = set(split_identifier_tokens(rem))
                if pk_tokens and pk_tokens.issubset(c_tokens):
                    score = 0.85
                    role_hit = role_prefix
                elif pk_tokens and c_tokens:
                    jaccard = len(pk_tokens & c_tokens) / len(pk_tokens | c_tokens)
                    if jaccard >= 0.65:
                        score = round(0.75 + 0.15 * jaccard, 3)
                        role_hit = role_prefix

            if score > best_score:
                best_score = score
                best_col = cand
                best_role = role_hit

        if best_col is None or best_score < 0.75:
            return None

        used_src.add(best_col.name)
        matched_pairs.append((best_col.name, pk_col.name))
        pair_scores.append(best_score)
        if best_role:
            detected_roles.add(best_role)

    if len(matched_pairs) != len(dst_pk_cols):
        return None

    role_alias: str | None = None
    if len(detected_roles) == 1:
        sole_role = next(iter(detected_roles))
        role_alias = f"{sole_role}_{normalize_entity_stem(dst_table.table_name)}"

    return matched_pairs, round(sum(pair_scores) / len(pair_scores), 3), role_alias


__all__ = [
    "ABBREVIATION_MAP",
    "ROLE_PLAYING_PREFIXES",
    "USER_ROLE_PREFIXES",
    "SELF_REF_ROLE_PREFIXES",
    "KEY_SUFFIXES",
    "GENERIC_KEY_NAMES",
    "strip_sti_namespace",
    "split_identifier_tokens",
    "singularize_token",
    "normalize_entity_stem",
    "strip_role_prefix",
    "strip_key_suffix",
    "lexical_fk_affinity",
    "align_composite_fk_columns",
]
