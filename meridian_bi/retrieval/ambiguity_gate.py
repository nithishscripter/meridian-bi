"""Pre-LLM Deterministic Ambiguity Gate (M2.5).

Enforces AGENTS.md §3.3:
  Disambiguate BEFORE invoking the LLM whenever retrieval encounters:
    1. Competing high-confidence metrics in the same metric_group (e.g.,
       `gross_revenue` vs `net_revenue` for "Show revenue by region").
    2. Unpinned role-playing dimensions in the same role_group (e.g.,
       `billing_state` vs `shipping_state` for "revenue by state").
    3. Multi-column entity literal collisions from trigram enum grounding
       (e.g., "Apple" matching both `products.brand` and `accounts.name`).

Emits a 1-click structured `ClarificationPrompt` instead of letting an LLM guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from meridian_bi.retrieval.hybrid_index import EnumGroundMatch, HybridSearchResult, RetrievalHit


AmbiguityType = Literal[
    "competing_metrics",
    "unpinned_role_playing_join",
    "ambiguous_entity_literal",
]


@dataclass(frozen=True)
class ClarificationOption:
    option_id: str
    label: str
    description: str
    binding_payload: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ClarificationPrompt:
    ambiguity_type: AmbiguityType
    question: str
    options: tuple[ClarificationOption, ...]


@dataclass(frozen=True)
class AmbiguityDecision:
    needs_clarification: bool
    prompts: tuple[ClarificationPrompt, ...] = ()
    resolved_metric_ids: tuple[str, ...] = ()
    resolved_dimension_ids: tuple[str, ...] = ()
    resolved_join_pins: tuple[str, ...] = ()
    resolved_enum_filters: tuple[EnumGroundMatch, ...] = ()


class AmbiguityGate:
    """Deterministic pre-LLM gate evaluating hybrid retrieval results."""

    def __init__(
        self,
        metric_score_ratio: float = 0.80,
        dimension_score_ratio: float = 0.80,
        enum_similarity_floor: float = 0.60,
    ) -> None:
        self.metric_score_ratio = metric_score_ratio
        self.dimension_score_ratio = dimension_score_ratio
        self.enum_similarity_floor = enum_similarity_floor

    def evaluate(
        self,
        query: str,
        retrieval: HybridSearchResult,
        user_selections: Optional[dict[str, str]] = None,
    ) -> AmbiguityDecision:
        selections = user_selections or {}
        q_low = query.lower()
        prompts: list[ClarificationPrompt] = []

        metric_hits = [h for h in retrieval.hits if h.card.object_type == "metric"]
        dim_hits = [h for h in retrieval.hits if h.card.object_type == "dimension"]

        resolved_metrics: list[str] = []
        resolved_dims: list[str] = []
        resolved_pins: list[str] = []
        resolved_enums: list[EnumGroundMatch] = []

        # ------------------------------------------------------------------
        # 1. Competing Metrics Check
        # ------------------------------------------------------------------
        selected_metric = selections.get("metric")
        if selected_metric:
            chosen = next((h for h in metric_hits if h.card.card_id == selected_metric or h.card.card_id == f"metric:{selected_metric}"), None)
            if chosen:
                resolved_metrics.append(chosen.card.card_id)
                resolved_pins.extend(chosen.card.join_pins)
        elif metric_hits:
            # Check if query explicitly names one metric unambiguously
            exact_named = [
                h for h in metric_hits
                if h.card.name.lower() in q_low or h.card.card_id.split(":", 1)[-1].replace("_", " ") in q_low
            ]
            if len(exact_named) == 1:
                resolved_metrics.append(exact_named[0].card.card_id)
                resolved_pins.extend(exact_named[0].card.join_pins)
            else:
                top_m = metric_hits[0]
                competitors = [top_m]
                for h in metric_hits[1:]:
                    same_group = (
                        top_m.card.group_key is not None
                        and h.card.group_key == top_m.card.group_key
                    )
                    close_score = h.rrf_score >= top_m.rrf_score * self.metric_score_ratio
                    if same_group and close_score:
                        competitors.append(h)

                if len(competitors) >= 2:
                    prompts.append(
                        ClarificationPrompt(
                            ambiguity_type="competing_metrics",
                            question=f"Multiple '{top_m.card.group_key}' metrics match your request. Which definition should be used?",
                            options=tuple(
                                ClarificationOption(
                                    option_id=h.card.card_id,
                                    label=h.card.name,
                                    description=str(h.card.metadata.get("expanded_formula_sql", h.card.text[:100])),
                                    binding_payload={"metric": h.card.card_id, "join_pins": list(h.card.join_pins)},
                                )
                                for h in competitors[:4]
                            ),
                        )
                    )
                else:
                    resolved_metrics.append(top_m.card.card_id)
                    resolved_pins.extend(top_m.card.join_pins)

        # ------------------------------------------------------------------
        # 2. Unpinned Role-Playing Dimension / Join Check
        # ------------------------------------------------------------------
        selected_dim = selections.get("dimension")
        if selected_dim:
            chosen = next((h for h in dim_hits if h.card.card_id == selected_dim or h.card.card_id == f"dimension:{selected_dim}"), None)
            if chosen:
                resolved_dims.append(chosen.card.card_id)
                resolved_pins.extend(chosen.card.join_pins)
        elif dim_hits:
            exact_dims = [
                h for h in dim_hits
                if h.card.name.lower() in q_low or h.card.card_id.split(":", 1)[-1].replace("_", " ") in q_low
            ]
            if len(exact_dims) == 1:
                resolved_dims.append(exact_dims[0].card.card_id)
                resolved_pins.extend(exact_dims[0].card.join_pins)
            else:
                # Group competing role-playing dimensions by `group_key`
                grouped: dict[str, list[RetrievalHit]] = {}
                for h in dim_hits:
                    if h.card.group_key:
                        grouped.setdefault(h.card.group_key, []).append(h)
                ambiguous_group_found = False
                for role_group, hits in grouped.items():
                    if len(hits) < 2:
                        continue
                    top_d = hits[0]
                    close_roles = [
                        h for h in hits
                        if h.rrf_score >= top_d.rrf_score * self.dimension_score_ratio
                    ]
                    if len(close_roles) >= 2:
                        ambiguous_group_found = True
                        prompts.append(
                            ClarificationPrompt(
                                ambiguity_type="unpinned_role_playing_join",
                                question=f"Which join relationship should be used for '{role_group.replace('_', ' ')}'?",
                                options=tuple(
                                    ClarificationOption(
                                        option_id=h.card.card_id,
                                        label=h.card.name,
                                        description=f"Pins join path: {', '.join(h.card.join_pins) or h.card.card_id}",
                                        binding_payload={"dimension": h.card.card_id, "join_pins": list(h.card.join_pins)},
                                    )
                                    for h in close_roles[:4]
                                ),
                            )
                        )
                if not ambiguous_group_found:
                    resolved_dims.append(dim_hits[0].card.card_id)
                    resolved_pins.extend(dim_hits[0].card.join_pins)

        # ------------------------------------------------------------------
        # 3. Ambiguous Entity Literal Check (same token matches 2+ distinct columns)
        # ------------------------------------------------------------------
        selected_enum = selections.get("entity_literal")
        strong_enums = [e for e in retrieval.enum_matches if e.trigram_similarity >= self.enum_similarity_floor]
        if selected_enum:
            chosen_e = next(
                (e for e in strong_enums if f"{e.table_fqn}.{e.column_name}={e.matched_value}" == selected_enum),
                None,
            )
            if chosen_e:
                resolved_enums.append(chosen_e)
        elif strong_enums:
            by_token: dict[str, list[EnumGroundMatch]] = {}
            for em in strong_enums:
                by_token.setdefault(em.query_token.lower(), []).append(em)
            for tok, matches in by_token.items():
                distinct_cols = {(m.table_fqn, m.column_name): m for m in matches}
                if len(distinct_cols) >= 2:
                    opts = list(distinct_cols.values())[:4]
                    prompts.append(
                        ClarificationPrompt(
                            ambiguity_type="ambiguous_entity_literal",
                            question=f"'{tok}' matches values in multiple columns. Which filter did you mean?",
                            options=tuple(
                                ClarificationOption(
                                    option_id=f"{m.table_fqn}.{m.column_name}={m.matched_value}",
                                    label=f"{m.table_fqn.split('.')[-1]}.{m.column_name} = '{m.matched_value}'",
                                    description=f"Similarity {m.trigram_similarity:.0%} ({m.row_freq} rows)",
                                    binding_payload={
                                        "entity_literal": f"{m.table_fqn}.{m.column_name}={m.matched_value}",
                                        "table_fqn": m.table_fqn,
                                        "column_name": m.column_name,
                                        "value": m.matched_value,
                                    },
                                )
                                for m in opts
                            ),
                        )
                    )
                else:
                    resolved_enums.append(matches[0])

        return AmbiguityDecision(
            needs_clarification=len(prompts) > 0,
            prompts=tuple(prompts),
            resolved_metric_ids=tuple(dict.fromkeys(resolved_metrics)),
            resolved_dimension_ids=tuple(dict.fromkeys(resolved_dims)),
            resolved_join_pins=tuple(dict.fromkeys(resolved_pins)),
            resolved_enum_filters=tuple(resolved_enums),
        )
