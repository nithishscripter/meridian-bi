"""Ambiguity Choice Learner & Default Join-Pin Promotion Engine.

Implements Phase 2.3 #3:
  - Tracks user disambiguation choices per ``(tenant_id, ambiguity_key, chosen_option_id)``.
  - Computes Laplace-smoothed dominance probability:
        P_dom = (selection_count + 1) / (total_context_count + K)
    where K = max(2, num_options).
  - Emits a 1-click ``default_join_pin_suggestion`` ImprovementCard when:
        selection_count >= 3 AND (selection_count / total_context_count) >= 0.80
        AND P_dom >= 0.65.
  - Accepting the card promotes the option into ``default_preferences``, which
    ``DeterministicAmbiguityGate.evaluate(..., default_preferences=...)`` honors
    automatically on subsequent queries.
"""

from __future__ import annotations

from typing import Sequence

from meridian_bi.feedback_engine.models import (
    FeedbackEvent,
    FeedbackEventType,
    FeedbackTargetKind,
    ImprovementCard,
)
from meridian_bi.feedback_engine.store import FeedbackRepository, new_id
from meridian_bi.security.isolation import TenantContext


class AmbiguityChoiceLearner:
    """Learns dominant disambiguation preferences and proposes 1-click defaults."""

    def __init__(
        self,
        store: FeedbackRepository,
        *,
        min_selections: int = 3,
        min_raw_share: float = 0.80,
        min_laplace_dominance: float = 0.65,
    ) -> None:
        self.store = store
        self.min_selections = min_selections
        self.min_raw_share = min_raw_share
        self.min_laplace_dominance = min_laplace_dominance

    @staticmethod
    def laplace_dominance(selection_count: int, total_count: int, num_options: int) -> float:
        """Compute Laplace-smoothed dominance probability for a candidate option."""
        k = max(2, int(num_options))
        return (selection_count + 1.0) / (total_count + k)

    def record_choice(
        self,
        ctx: TenantContext,
        *,
        ambiguity_type: str,
        ambiguity_key: str,
        chosen_option_id: str,
        chosen_join_pins: Sequence[str] = (),
        num_options: int = 2,
        actor_id: str = "analyst",
    ) -> ImprovementCard | None:
        """Record a user disambiguation choice and return an ImprovementCard if dominance threshold is met."""
        stat, total = self.store.increment_ambiguity_preference(
            ctx, ambiguity_key, chosen_option_id
        )
        raw_share = stat.selection_count / max(1, total)
        p_dom = self.laplace_dominance(stat.selection_count, total, num_options)

        self.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.AMBIGUITY_RESOLVED,
                target_kind=FeedbackTargetKind.AMBIGUITY_PROMPT,
                target_id=ambiguity_key,
                payload={
                    "ambiguity_type": ambiguity_type,
                    "chosen_option_id": chosen_option_id,
                    "chosen_join_pins": list(chosen_join_pins),
                    "selection_count": stat.selection_count,
                    "total_context_count": total,
                    "raw_share": round(raw_share, 4),
                    "laplace_dominance": round(p_dom, 4),
                },
            ),
        )

        if (
            not stat.promoted_to_default
            and stat.selection_count >= self.min_selections
            and raw_share >= self.min_raw_share
            and p_dom >= self.min_laplace_dominance
        ):
            dedupe_key = f"default_pin:{ambiguity_key}:{chosen_option_id}"
            card = ImprovementCard(
                card_id=new_id("card"),
                tenant_id=ctx.tenant_id,
                card_kind="default_join_pin_suggestion",
                title=f"Set '{chosen_option_id}' as default for {ambiguity_key}",
                description=(
                    f"Users selected '{chosen_option_id}' {stat.selection_count}/{total} times "
                    f"({raw_share:.0%}, Laplace dominance {p_dom:.2f}). "
                    f"Promote to automatic default to skip future clarification prompts."
                ),
                suggested_action={
                    "action": "promote_default_preference",
                    "ambiguity_type": ambiguity_type,
                    "ambiguity_key": ambiguity_key,
                    "default_option_id": chosen_option_id,
                    "join_pins": list(chosen_join_pins),
                },
                occurrence_count=stat.selection_count,
                status="open",
            )
            return self.store.upsert_improvement_card(ctx, dedupe_key, card)
        return None

    def accept_default_card(
        self,
        ctx: TenantContext,
        card_id: str,
        *,
        actor_id: str = "analyst",
    ) -> dict[str, str]:
        """Accept a ``default_join_pin_suggestion`` card and promote it into active defaults."""
        card = self.store.get_improvement_card(ctx, card_id)
        if card is None:
            raise KeyError(f"ImprovementCard '{card_id}' not found for tenant.")
        action = card.suggested_action
        amb_key = str(action.get("ambiguity_key", ""))
        opt_id = str(action.get("default_option_id", ""))
        if not amb_key or not opt_id:
            raise ValueError("ImprovementCard missing ambiguity_key/default_option_id.")
        self.store.promote_ambiguity_default(ctx, amb_key, opt_id)
        self.store.update_improvement_card_status(ctx, card_id, "accepted")
        self.store.append_event(
            ctx,
            FeedbackEvent(
                event_id=new_id("evt"),
                tenant_id=ctx.tenant_id,
                actor_id=actor_id,
                event_type=FeedbackEventType.AMBIGUITY_RESOLVED,
                target_kind=FeedbackTargetKind.AMBIGUITY_PROMPT,
                target_id=amb_key,
                payload={
                    "action": "promoted_default",
                    "card_id": card_id,
                    "default_option_id": opt_id,
                },
            ),
        )
        return self.store.get_default_preferences(ctx)

    def dismiss_card(self, ctx: TenantContext, card_id: str) -> ImprovementCard | None:
        """Dismiss a pending default preference suggestion card."""
        return self.store.update_improvement_card_status(ctx, card_id, "dismissed")

    def get_default_preferences(self, ctx: TenantContext) -> dict[str, str]:
        """Return all promoted ambiguity defaults for the active tenant."""
        return self.store.get_default_preferences(ctx)


__all__ = ["AmbiguityChoiceLearner"]
