"""Deterministic Fiscal Calendar & Dialect-Aware Time Window Resolver (M2.4).

Enforces AGENTS.md §1.1: NO LLM may guess fiscal year boundaries or timezone
truncation syntax. Resolves relative business periods deterministically using
`zoneinfo.ZoneInfo` and emits RDBMS-native SQL predicates & `DATE_TRUNC`
expressions across PostgreSQL, MySQL, MariaDB, Oracle, MSSQL, SQLite,
Snowflake, BigQuery, ClickHouse, and DuckDB.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from meridian_bi.engine.dialects import DialectRegistry


WeekStartDay = Literal["monday", "sunday", "saturday"]
_WEEKDAY_IDX: dict[WeekStartDay, int] = {"monday": 0, "sunday": 6, "saturday": 5}


@dataclass(frozen=True)
class FiscalCalendarConfig:
    timezone: str = "UTC"
    fiscal_year_start_month: int = 1  # 1=Jan, 2=Feb, 4=Apr, 7=Jul, 10=Oct, etc.
    week_start_day: WeekStartDay = "monday"

    def __post_init__(self) -> None:
        if not 1 <= self.fiscal_year_start_month <= 12:
            raise ValueError("fiscal_year_start_month must be between 1 and 12.")
        ZoneInfo(self.timezone)  # Validate IANA tz name eagerly


@dataclass(frozen=True)
class ResolvedDateWindow:
    phrase: str
    label: str
    start_date: date
    end_date_exclusive: date
    dialect: str
    timezone: str
    sql_predicate: str
    date_trunc_expr: str


def _add_months(d: date, months: int) -> date:
    total = (d.year * 12 + (d.month - 1)) + months
    year = total // 12
    month = (total % 12) + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _format_date_literal(dialect: str, d: date) -> str:
    canonical = DialectRegistry.get(dialect).canonical_name
    iso = d.isoformat()
    if canonical == "oracle":
        return f"DATE '{iso}'"
    if canonical == "mssql":
        return f"CAST('{iso}' AS DATE)"
    return f"'{iso}'"


class FiscalCalendarResolver:
    """Resolves natural-language fiscal & calendar date expressions deterministically."""

    _EXPLICIT_FY_RE = re.compile(r"\bfy\s*[-_]?\s*(\d{4})\b", re.IGNORECASE)
    _EXPLICIT_FQ_RE = re.compile(r"\bq([1-4])\s*(?:fy\s*[-_]?\s*(\d{4}))?\b", re.IGNORECASE)
    _LAST_N_DAYS_RE = re.compile(r"\blast\s+(\d{1,4})\s+days?\b", re.IGNORECASE)

    def __init__(self, config: Optional[FiscalCalendarConfig] = None) -> None:
        self.config = config or FiscalCalendarConfig()

    def current_fiscal_year(self, ref_date: date) -> int:
        """Fiscal year label convention: FY is named after its ENDING calendar year
        when start_month > 1 (e.g. Apr 1 2025 – Mar 31 2026 = FY2026),
        or equals calendar year when start_month == 1."""
        m = self.config.fiscal_year_start_month
        if m == 1:
            return ref_date.year
        return ref_date.year + 1 if ref_date.month >= m else ref_date.year

    def fiscal_year_bounds(self, fy_year: int) -> tuple[date, date]:
        m = self.config.fiscal_year_start_month
        start_cal_year = fy_year if m == 1 else fy_year - 1
        start = date(start_cal_year, m, 1)
        end_exclusive = date(start_cal_year + 1, m, 1)
        return start, end_exclusive

    def fiscal_quarter_bounds(self, fy_year: int, quarter: int) -> tuple[date, date]:
        if quarter not in (1, 2, 3, 4):
            raise ValueError("Fiscal quarter must be 1, 2, 3, or 4.")
        fy_start, _ = self.fiscal_year_bounds(fy_year)
        q_start = _add_months(fy_start, (quarter - 1) * 3)
        q_end = _add_months(q_start, 3)
        return q_start, q_end

    def current_fiscal_quarter(self, ref_date: date) -> tuple[int, int]:
        fy = self.current_fiscal_year(ref_date)
        fy_start, _ = self.fiscal_year_bounds(fy)
        months_elapsed = (ref_date.year - fy_start.year) * 12 + (ref_date.month - fy_start.month)
        return fy, (months_elapsed // 3) + 1

    def resolve(
        self,
        phrase: str,
        column_expr: str,
        dialect: str = "postgres",
        grain: Literal["day", "week", "month", "quarter", "year"] = "month",
        now_utc: Optional[datetime] = None,
    ) -> ResolvedDateWindow:
        tz = ZoneInfo(self.config.timezone)
        ref_dt = (now_utc or datetime.now(tz)).astimezone(tz)
        today = ref_dt.date()
        low = phrase.strip().lower()

        # 1. Explicit fiscal quarter e.g. "Q1 FY2026" or "Q2"
        fq_m = self._EXPLICIT_FQ_RE.search(low)
        if fq_m:
            q_num = int(fq_m.group(1))
            fy = int(fq_m.group(2)) if fq_m.group(2) else self.current_fiscal_year(today)
            start, end_excl = self.fiscal_quarter_bounds(fy, q_num)
            label = f"Q{q_num} FY{fy}"

        # 2. Explicit fiscal year e.g. "FY2026"
        elif self._EXPLICIT_FY_RE.search(low):
            fy = int(self._EXPLICIT_FY_RE.search(low).group(1))  # type: ignore[union-attr]
            start, end_excl = self.fiscal_year_bounds(fy)
            label = f"FY{fy}"

        # 3. Relative fiscal year / YTD
        elif any(k in low for k in ("this fiscal year", "current fiscal year", "fiscal ytd", "ytd")):
            fy = self.current_fiscal_year(today)
            start, end_fy = self.fiscal_year_bounds(fy)
            if "ytd" in low:
                end_excl = today + timedelta(days=1)
                label = f"FY{fy} YTD"
            else:
                end_excl = end_fy
                label = f"FY{fy}"

        elif any(k in low for k in ("last fiscal year", "previous fiscal year", "prior fiscal year")):
            fy = self.current_fiscal_year(today) - 1
            start, end_excl = self.fiscal_year_bounds(fy)
            label = f"FY{fy}"

        # 4. Relative fiscal quarter
        elif any(k in low for k in ("this fiscal quarter", "current fiscal quarter", "this quarter", "qtd")):
            fy, q = self.current_fiscal_quarter(today)
            start, end_q = self.fiscal_quarter_bounds(fy, q)
            end_excl = (today + timedelta(days=1)) if "qtd" in low else end_q
            label = f"Q{q} FY{fy}"

        elif any(k in low for k in ("last fiscal quarter", "previous fiscal quarter", "last quarter")):
            fy, q = self.current_fiscal_quarter(today)
            if q == 1:
                fy, q = fy - 1, 4
            else:
                q -= 1
            start, end_excl = self.fiscal_quarter_bounds(fy, q)
            label = f"Q{q} FY{fy}"

        # 5. Last N days
        elif self._LAST_N_DAYS_RE.search(low):
            days = int(self._LAST_N_DAYS_RE.search(low).group(1))  # type: ignore[union-attr]
            end_excl = today + timedelta(days=1)
            start = end_excl - timedelta(days=days)
            label = f"Last {days} Days"

        # 6. Month windows
        elif any(k in low for k in ("this month", "mtd")):
            start = date(today.year, today.month, 1)
            end_excl = (today + timedelta(days=1)) if "mtd" in low else _add_months(start, 1)
            label = f"{start.strftime('%Y-%m')} ({'MTD' if 'mtd' in low else 'Full Month'})"

        elif any(k in low for k in ("last month", "previous month")):
            this_m = date(today.year, today.month, 1)
            start = _add_months(this_m, -1)
            end_excl = this_m
            label = start.strftime("%Y-%m")

        # 7. Week windows honoring tenant week_start_day
        elif any(k in low for k in ("this week", "last week")):
            target_wd = _WEEKDAY_IDX[self.config.week_start_day]
            offset = (today.weekday() - target_wd) % 7
            this_week_start = today - timedelta(days=offset)
            if "last week" in low:
                start = this_week_start - timedelta(days=7)
                end_excl = this_week_start
                label = f"Last Week ({start.isoformat()})"
            else:
                start = this_week_start
                end_excl = this_week_start + timedelta(days=7)
                label = f"This Week ({start.isoformat()})"
        else:
            raise ValueError(f"Unrecognized fiscal/time phrase: '{phrase}'")

        start_lit = _format_date_literal(dialect, start)
        end_lit = _format_date_literal(dialect, end_excl)
        predicate = f"{column_expr} >= {start_lit} AND {column_expr} < {end_lit}"
        trunc = DialectRegistry.build_date_trunc_expr(
            dialect=dialect,
            col_expr=column_expr,
            grain=grain,
            tz_name=self.config.timezone,
        )
        return ResolvedDateWindow(
            phrase=phrase,
            label=label,
            start_date=start,
            end_date_exclusive=end_excl,
            dialect=DialectRegistry.get(dialect).canonical_name,
            timezone=self.config.timezone,
            sql_predicate=predicate,
            date_trunc_expr=trunc,
        )

    _TIME_PHRASE_PATTERNS = (
        re.compile(r"\bq[1-4]\s*(?:fy\s*[-_]?\s*\d{4})\b", re.IGNORECASE),
        re.compile(r"\bfy\s*[-_]?\s*\d{4}\b", re.IGNORECASE),
        re.compile(r"\b(?:this|current|last|previous|prior)\s+fiscal\s+(?:year|quarter)\b", re.IGNORECASE),
        re.compile(r"\bfiscal\s+ytd\b|\bytd\b|\bqtd\b|\bmtd\b", re.IGNORECASE),
        re.compile(r"\b(?:this|current|last|previous)\s+(?:quarter|month|week)\b", re.IGNORECASE),
        re.compile(r"\blast\s+\d{1,4}\s+days?\b", re.IGNORECASE),
        re.compile(r"\bq[1-4]\b", re.IGNORECASE),
    )

    def extract_time_phrase(self, question: str) -> Optional[str]:
        """Deterministically extract a supported fiscal/time phrase from a free-text question."""
        for pat in self._TIME_PHRASE_PATTERNS:
            m = pat.search(question)
            if m:
                return m.group(0).strip()
        return None

    def extract_and_resolve(
        self,
        question: str,
        column_expr: str,
        dialect: str = "postgres",
        grain: Literal["day", "week", "month", "quarter", "year"] = "month",
        now_utc: Optional[datetime] = None,
    ) -> Optional[ResolvedDateWindow]:
        """Extract any fiscal/calendar phrase from ``question`` and resolve it, or return ``None``."""
        phrase = self.extract_time_phrase(question)
        if not phrase:
            return None
        return self.resolve(
            phrase=phrase,
            column_expr=column_expr,
            dialect=dialect,
            grain=grain,
            now_utc=now_utc,
        )

