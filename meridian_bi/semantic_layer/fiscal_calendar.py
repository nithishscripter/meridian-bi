"""Deterministic Fiscal Calendar & Dialect-Aware Time Window Resolver for semantic_layer.

Re-exports ``FiscalCalendarResolver``, ``FiscalCalendarConfig``, ``ResolvedDateWindow``,
and ``WeekStartDay`` alongside the Pydantic ``FiscalCalendarModel`` adapter helper.
"""

from __future__ import annotations

from meridian_bi.semantic_layer.models import FiscalCalendarModel
from meridian_bi.semantics.fiscal_calendar import (
    FiscalCalendarConfig,
    FiscalCalendarResolver,
    ResolvedDateWindow,
    WeekStartDay,
)


def resolver_from_model(model: FiscalCalendarModel | None = None) -> FiscalCalendarResolver:
    """Build a ``FiscalCalendarResolver`` from a canonical Pydantic ``FiscalCalendarModel``."""
    if model is None:
        return FiscalCalendarResolver()
    return FiscalCalendarResolver(
        FiscalCalendarConfig(
            timezone=model.timezone,
            fiscal_year_start_month=model.fiscal_year_start_month,
            week_start_day=model.week_start_day,
        )
    )


__all__ = [
    "WeekStartDay",
    "FiscalCalendarConfig",
    "ResolvedDateWindow",
    "FiscalCalendarResolver",
    "resolver_from_model",
]
