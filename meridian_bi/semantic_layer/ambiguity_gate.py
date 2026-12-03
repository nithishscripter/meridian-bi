"""Hardened Pre-LLM Deterministic Ambiguity Gate.

Enforces docs/03-SEMANTIC-AND-CONTEXT.md §3 & AGENTS.md §3.3 BEFORE LLM invocation:
  1. Competing Metrics Collision: detects 2+ distinct Layer 2 metrics within the close
     relevance margin (``<= 0.05`` normalized RRF delta OR shared ``group_key`` within
     ``>= 0.80`` score ratio) when neither was explicitly named.
  2. Unpinned Role-Playing Joins: checks BOTH competing role-pinned Layer 2 dimensions
     AND graph-level ``SteinerJoinPlan.unpinned_role_ambiguities``.
  3. Ambiguous Entity Literals: detects BOTH multi-column collisions (``"Apple"`` in
     ``products.brand`` vs ``accounts.name``) AND same-column multi-value collisions
     (``"Apex"`` matching ``Apex Corp``, ``Apex Labs``, ``Apex Logistics``), while
     auto-resolving unambiguous exact matches.
  4. Emits stable ``ambiguity_key`` per prompt and honors ``default_preferences`` learned
     by the Milestone 4 Feedback Flywheel alongside 1-click ``user_selections``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from meridian_bi._pydantic_compat import BaseModel, ConfigDict, Field
from meridian_bi.semantic_layer.hybrid_retrieval import (
    EnumGroundMatch,
    FourChannelSearchResult,
    RetrievalHit,
)

if TYPE_CHECKING:
    from meridian_bi.join_graph.steiner_engine import SteinerJoinPlan

AmbiguityType = Literal[
    "competing_metrics",
    "unpinned_role_playing_join",
    "ambiguous_entity_literal",
]


class ClarificationOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    option_id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    description: str = ""
    binding_payload: dict[str, Any] = Field(default_factory=dict)


class ClarificationPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ambiguity_key: str = Field(..., min_length=1)
    ambiguity_type: AmbiguityType
    question: str = Field(..., min_length=1)
    options: list[ClarificationOption] = Field(..., min_length=2)


class AmbiguityDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    needs_clarification: bool = False
    prompts: list[ClarificationPrompt] = Field(default_factory=list)
    resolved_metric_ids: list[str] = Field(default_factory=list)
    resolved_dimension_ids: list[str] = Field(default_factory=list)
    resolved_join_pins: list[str] = Field(default_factory=list)
    resolved_enum_filters: list[EnumGroundMatch] = Field(default_factory=list)
    applied_default_keys: list[str] = Field(default_factory=list)


class DeterministicAmbiguityGate:
    """Deterministic pre-LLM gate evaluating 4-channel retrieval + Steiner join plan."""

    def __init__(
        self,
        *,
        metric_rrf_margin: float = 0.05,
        metric_score_ratio: float = 0.80,
        dimension_score_ratio: float = 0.80,
        enum_similarity_floor: float = 0.55,
    ) -> None:
        self.metric_rrf_margin = metric_rrf_margin
        self.metric_score_ratio = metric_score_ratio
        self.dimension_score_ratio = dimension_score_ratio
        self.enum_similarity_floor = enum_similarity_floor

    def evaluate(
        self,
        query: str,
        retrieval: FourChannelSearchResult,
        *,
        join_plan: SteinerJoinPlan | None = None,
        user_selections: dict[str, str] | None = None,
        default_preferences: dict[str, str] | None = None,
    ) -> AmbiguityDecision:
        selections = dict(user_selections or {})
        defaults = dict(default_preferences or {})
        q_low = query.lower()

        prompts: list[ClarificationPrompt] = []
        resolved_metrics: list[str] = []
        resolved_dims: list[str] = []
        resolved_pins: list[str] = []
        resolved_enums: list[EnumGroundMatch] = []
        applied_defaults: list[str] = []

        metric_hits = [h for h in retrieval.hits if h.card.object_type == "metric"]
        dim_hits = [h for h in retrieval.hits if h.card.object_type == "dimension"]
        q_words = set(w for w in q_low.replace("_", " ").split() if len(w) >= 3)

        def _is_metric_mentioned(hit: RetrievalHit) -> bool:
            if hit.synonym_boost > 0.0:
                return True
            if hit.card.group_key and hit.card.group_key.lower() in q_low:
                return True
            name_words = {
                w
                for term in (hit.card.name, *hit.card.synonyms)
                for w in term.lower().replace("_", " ").split()
                if len(w) >= 3
            }
            return bool(name_words & q_words)

        # ------------------------------------------------------------------
        # 1. Competing Metrics Collision Check
        # ------------------------------------------------------------------
        if metric_hits:
            exact_named = [
                h
                for h in metric_hits
                if h.card.name.lower() in q_low
                or h.card.card_id.split(":", 1)[-1].replace("_", " ") in q_low
            ]
            relevant_metrics = [h for h in metric_hits if _is_metric_mentioned(h)]
            top_m = relevant_metrics[0] if relevant_metrics else metric_hits[0]
            competitors = [top_m]
            for h in (relevant_metrics[1:] if relevant_metrics else ()):
                same_group = (
                    top_m.card.group_key is not None
                    and h.card.group_key == top_m.card.group_key
                )
                norm_gap = abs(top_m.rrf_score - h.rrf_score) / max(top_m.rrf_score, 1e-6)
                close_margin = norm_gap <= self.metric_rrf_margin
                close_ratio = h.rrf_score >= top_m.rrf_score * self.metric_score_ratio
                if (same_group and close_ratio) or close_margin:
                    competitors.append(h)

            amb_key = "metric_collision:" + "|".join(
                sorted(c.card.card_id for c in competitors[:4])
            )
            chosen_id = (
                selections.get(amb_key)
                or selections.get("metric")
                or defaults.get(amb_key)
            )

            if chosen_id:
                chosen = next(
                    (
                        h
                        for h in metric_hits
                        if h.card.card_id == chosen_id
                        or h.card.card_id == f"metric:{chosen_id}"
                    ),
                    None,
                )
                if chosen is not None:
                    resolved_metrics.append(chosen.card.card_id)
                    resolved_pins.extend(chosen.card.join_pins)
                    if amb_key in defaults and amb_key not in selections and "metric" not in selections:
                        applied_defaults.append(amb_key)
            elif len(exact_named) == 1:
                resolved_metrics.append(exact_named[0].card.card_id)
                resolved_pins.extend(exact_named[0].card.join_pins)
            elif len(competitors) >= 2:
                group_label = top_m.card.group_key or "matching"
                prompts.append(
                    ClarificationPrompt(
                        ambiguity_key=amb_key,
                        ambiguity_type="competing_metrics",
                        question=(
                            f"Multiple '{group_label}' metrics match your request. "
                            f"Which definition should be used?"
                        ),
                        options=[
                            ClarificationOption(
                                option_id=h.card.card_id,
                                label=h.card.name,
                                description=str(
                                    h.card.metadata.get("expanded_formula_sql", h.card.text[:100])
                                ),
                                binding_payload={
                                    "metric": h.card.card_id,
                                    "join_pins": list(h.card.join_pins),
                                },
                            )
                            for h in competitors[:4]
                        ],
                    )
                )
            else:
                resolved_metrics.append(top_m.card.card_id)
                resolved_pins.extend(top_m.card.join_pins)

        # ------------------------------------------------------------------
        # 2A. Semantic Role-Playing Dimension Ambiguity Check
        # ------------------------------------------------------------------
        resolved_role_dim = False
        if dim_hits:
            exact_dims = [
                h
                for h in dim_hits
                if h.card.name.lower() in q_low
                or h.card.card_id.split(":", 1)[-1].replace("_", " ") in q_low
            ]
            if len(exact_dims) == 1:
                resolved_dims.append(exact_dims[0].card.card_id)
                resolved_pins.extend(exact_dims[0].card.join_pins)
                resolved_role_dim = True
            else:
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
                        h
                        for h in hits
                        if h.rrf_score >= top_d.rrf_score * self.dimension_score_ratio
                    ]
                    if len(close_roles) < 2:
                        continue

                    amb_key = f"role_dim:{role_group}"
                    chosen_dim = (
                        selections.get(amb_key)
                        or selections.get("dimension")
                        or defaults.get(amb_key)
                    )
                    if chosen_dim:
                        chosen = next(
                            (
                                h
                                for h in close_roles
                                if h.card.card_id == chosen_dim
                                or h.card.card_id == f"dimension:{chosen_dim}"
                            ),
                            None,
                        )
                        if chosen is not None:
                            resolved_dims.append(chosen.card.card_id)
                            resolved_pins.extend(chosen.card.join_pins)
                            resolved_role_dim = True
                            if amb_key in defaults and amb_key not in selections and "dimension" not in selections:
                                applied_defaults.append(amb_key)
                            continue

                    ambiguous_group_found = True
                    label = role_group.split(":")[-1].replace("_", " ")
                    prompts.append(
                        ClarificationPrompt(
                            ambiguity_key=amb_key,
                            ambiguity_type="unpinned_role_playing_join",
                            question=f"Which join relationship should be used for '{label}'?",
                            options=[
                                ClarificationOption(
                                    option_id=h.card.card_id,
                                    label=h.card.name,
                                    description=(
                                        f"Pins join path: {', '.join(h.card.join_pins) or h.card.card_id}"
                                    ),
                                    binding_payload={
                                        "dimension": h.card.card_id,
                                        "join_pins": list(h.card.join_pins),
                                    },
                                )
                                for h in close_roles[:4]
                            ],
                        )
                    )

                if not ambiguous_group_found and not resolved_role_dim:
                    resolved_dims.append(dim_hits[0].card.card_id)
                    resolved_pins.extend(dim_hits[0].card.join_pins)

        # ------------------------------------------------------------------
        # 2B. Graph-Level Unpinned Role-Playing Join Ambiguity (from SteinerJoinPlan)
        # ------------------------------------------------------------------
        if join_plan is not None and join_plan.unpinned_role_ambiguities:
            already_pinned_lower = {p.lower() for p in resolved_pins}
            for r_amb in join_plan.unpinned_role_ambiguities:
                # Skip if already resolved by a semantic dimension pin above
                if any(
                    ename.lower() in already_pinned_lower
                    for ename in r_amb.candidate_edge_names
                ):
                    continue
                if any(
                    alias.lower() in already_pinned_lower
                    for alias in r_amb.candidate_role_aliases
                ):
                    continue

                amb_key = f"role_join:{r_amb.source_table}->{r_amb.target_table}"
                chosen_edge = (
                    selections.get(amb_key)
                    or selections.get("join_pin")
                    or defaults.get(amb_key)
                )
                if chosen_edge and (
                    chosen_edge in r_amb.candidate_edge_names
                    or chosen_edge in r_amb.candidate_role_aliases
                ):
                    resolved_pins.append(chosen_edge)
                    if amb_key in defaults and amb_key not in selections and "join_pin" not in selections:
                        applied_defaults.append(amb_key)
                    continue

                prompts.append(
                    ClarificationPrompt(
                        ambiguity_key=amb_key,
                        ambiguity_type="unpinned_role_playing_join",
                        question=(
                            f"Multiple active join paths exist between "
                            f"{r_amb.source_table.split('.')[-1]} and "
                            f"{r_amb.target_table.split('.')[-1]}. Which join path should be used?"
                        ),
                        options=[
                            ClarificationOption(
                                option_id=ename,
                                label=ename.replace("_", " ").title(),
                                description=f"Pin edge '{ename}' ({r_amb.source_table} -> {r_amb.target_table})",
                                binding_payload={"join_pin": ename, "join_pins": [ename]},
                            )
                            for ename in r_amb.candidate_edge_names[:4]
                        ],
                    )
                )

        # ------------------------------------------------------------------
        # 3. Ambiguous Entity Literal Check (Multi-Column AND Same-Column Multi-Value)
        # ------------------------------------------------------------------
        strong_enums = [
            e
            for e in retrieval.enum_matches
            if e.trigram_similarity >= self.enum_similarity_floor
        ]
        if strong_enums:
            # Subsume constituent sub-token matches when a longer query phrase has an exact match
            # on the same (table_fqn, column_name) (e.g., exact "apex labs" subsumes partial "apex").
            exact_phrase_cols: list[tuple[str, str, set[str]]] = [
                (e.table_fqn, e.column_name, set(e.query_token.lower().split()))
                for e in strong_enums
                if e.trigram_similarity >= 0.999 and " " in e.query_token.strip()
            ]
            if exact_phrase_cols:
                filtered_enums: list[EnumGroundMatch] = []
                for e in strong_enums:
                    e_words = set(e.query_token.lower().split())
                    subsumed = (
                        e.trigram_similarity < 0.999
                        and any(
                            e.table_fqn == tf
                            and e.column_name == cn
                            and e_words < p_words
                            for tf, cn, p_words in exact_phrase_cols
                        )
                    )
                    if not subsumed:
                        filtered_enums.append(e)
                strong_enums = filtered_enums

            by_token: dict[str, list[EnumGroundMatch]] = {}
            for em in strong_enums:
                by_token.setdefault(em.query_token.lower(), []).append(em)

            for tok, matches in by_token.items():
                # Deduplicate by (table, col, matched_value)
                unique_matches: dict[tuple[str, str, str], EnumGroundMatch] = {}
                for m in matches:
                    key = (m.table_fqn, m.column_name, m.matched_value)
                    if key not in unique_matches or m.trigram_similarity > unique_matches[key].trigram_similarity:
                        unique_matches[key] = m
                candidates = sorted(
                    unique_matches.values(),
                    key=lambda m: (-m.trigram_similarity, -m.row_freq, m.table_fqn, m.column_name, m.matched_value),
                )

                exact_matches = [m for m in candidates if m.trigram_similarity >= 0.999]
                distinct_cols = {(m.table_fqn, m.column_name) for m in candidates}

                # Ambiguous if:
                #   (a) 2+ distinct columns match (even if exact, e.g. "Apple" in brand AND account), OR
                #   (b) 2+ distinct literal values match in the same column with no single exact winner
                is_ambiguous = len(distinct_cols) >= 2 or (
                    len(candidates) >= 2 and len(exact_matches) != 1
                )

                amb_key = f"entity_literal:{tok}"
                chosen_enum = (
                    selections.get(amb_key)
                    or selections.get("entity_literal")
                    or defaults.get(amb_key)
                )
                if chosen_enum:
                    hit = next(
                        (
                            m
                            for m in candidates
                            if f"{m.table_fqn}.{m.column_name}={m.matched_value}" == chosen_enum
                        ),
                        None,
                    )
                    if hit is not None:
                        resolved_enums.append(hit)
                        if amb_key in defaults and amb_key not in selections and "entity_literal" not in selections:
                            applied_defaults.append(amb_key)
                        continue

                if is_ambiguous:
                    opts = candidates[:4]
                    q_text = (
                        f"'{tok}' matches values across multiple columns. Which filter did you mean?"
                        if len(distinct_cols) >= 2
                        else f"'{tok}' matches multiple values in {opts[0].table_fqn.split('.')[-1]}.{opts[0].column_name}. Which value did you mean?"
                    )
                    prompts.append(
                        ClarificationPrompt(
                            ambiguity_key=amb_key,
                            ambiguity_type="ambiguous_entity_literal",
                            question=q_text,
                            options=[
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
                            ],
                        )
                    )
                else:
                    winner = exact_matches[0] if len(exact_matches) == 1 else candidates[0]
                    resolved_enums.append(winner)

        return AmbiguityDecision(
            needs_clarification=len(prompts) > 0,
            prompts=prompts,
            resolved_metric_ids=list(dict.fromkeys(resolved_metrics)),
            resolved_dimension_ids=list(dict.fromkeys(resolved_dims)),
            resolved_join_pins=list(dict.fromkeys(resolved_pins)),
            resolved_enum_filters=resolved_enums,
            applied_default_keys=list(dict.fromkeys(applied_defaults)),
        )


__all__ = [
    "AmbiguityType",
    "ClarificationOption",
    "ClarificationPrompt",
    "AmbiguityDecision",
    "DeterministicAmbiguityGate",
]
