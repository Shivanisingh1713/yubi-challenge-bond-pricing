"""Business-day calendars, EOM month arithmetic, and ISDA date-rolling conventions."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date, timedelta
from functools import lru_cache
from typing import Iterable

from src.domain.enums import BusinessDayConvention
from src.domain.exceptions import CalendarError


def last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day (28..31) for the given year and month."""
    return std_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if d is the final calendar day of its month."""
    return d.day == last_day_of_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Add (or subtract) calendar months, clamping to month-end or preserving EOM."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    max_day = last_day_of_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        return date(target_year, target_month, max_day)
    return date(target_year, target_month, min(d.day, max_day))


class HolidayCalendar:
    """Deterministic business-day calendar supporting weekend and fixed/custom holidays."""

    def __init__(
        self,
        name: str,
        weekend_days: frozenset[int] = frozenset({5, 6}),
        fixed_month_days: frozenset[tuple[int, int]] = frozenset(),
        explicit_holidays: Iterable[date] = (),
    ) -> None:
        self.name = name
        self.weekend_days = weekend_days
        self.fixed_month_days = fixed_month_days
        self.explicit_holidays = frozenset(explicit_holidays)

    def is_business_day(self, d: date) -> bool:
        """Return True if d is neither a weekend nor a holiday."""
        if d.weekday() in self.weekend_days:
            return False
        if (d.month, d.day) in self.fixed_month_days:
            return False
        if d in self.explicit_holidays:
            return False
        return True

    def add_business_days(self, d: date, days: int) -> date:
        """Shift date by signed business days."""
        if days == 0:
            return d
        step = 1 if days > 0 else -1
        remaining = abs(days)
        curr = d
        guard = 0
        while remaining > 0:
            curr += timedelta(days=step)
            if self.is_business_day(curr):
                remaining -= 1
            guard += 1
            if guard > 10000:
                raise CalendarError(f"Exceeded max search steps in calendar '{self.name}'.")
        return curr


_BUILTIN_CALENDARS: dict[str, HolidayCalendar] = {
    "WEEKEND_ONLY": HolidayCalendar(name="WEEKEND_ONLY"),
    "IN_MUMBAI": HolidayCalendar(
        name="IN_MUMBAI",
        fixed_month_days=frozenset(
            {
                (1, 26),   # Republic Day
                (4, 14),   # Ambedkar Jayanti
                (5, 1),    # Maharashtra Day
                (8, 15),   # Independence Day
                (10, 2),   # Gandhi Jayanti
                (12, 25),  # Christmas
            }
        ),
    ),
    "US_NYC": HolidayCalendar(
        name="US_NYC",
        fixed_month_days=frozenset(
            {
                (1, 1),    # New Year's Day
                (6, 19),   # Juneteenth
                (7, 4),    # Independence Day
                (11, 11),  # Veterans Day
                (12, 25),  # Christmas Day
            }
        ),
    ),
    "TARGET": HolidayCalendar(
        name="TARGET",
        fixed_month_days=frozenset(
            {
                (1, 1),
                (5, 1),
                (12, 25),
                (12, 26),
            }
        ),
    ),
}


@lru_cache(maxsize=32)
def get_calendar(name: str) -> HolidayCalendar:
    """Resolve a built-in holiday calendar by name (case-insensitive)."""
    key = name.upper()
    if key not in _BUILTIN_CALENDARS:
        raise CalendarError(
            f"Unknown calendar '{name}'. Supported: {sorted(_BUILTIN_CALENDARS.keys())}"
        )
    return _BUILTIN_CALENDARS[key]


def roll_date(d: date, convention: BusinessDayConvention, calendar: HolidayCalendar) -> date:
    """Adjust date according to the specified ISDA business-day convention."""
    if convention == BusinessDayConvention.UNADJUSTED or calendar.is_business_day(d):
        return d

    if convention in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
        curr = d
        while not calendar.is_business_day(curr):
            curr += timedelta(days=1)
        if convention == BusinessDayConvention.MODIFIED_FOLLOWING and curr.month != d.month:
            curr = d
            while not calendar.is_business_day(curr):
                curr -= timedelta(days=1)
        return curr

    if convention in (BusinessDayConvention.PRECEDING, BusinessDayConvention.MODIFIED_PRECEDING):
        curr = d
        while not calendar.is_business_day(curr):
            curr -= timedelta(days=1)
        if convention == BusinessDayConvention.MODIFIED_PRECEDING and curr.month != d.month:
            curr = d
            while not calendar.is_business_day(curr):
                curr += timedelta(days=1)
        return curr

    raise CalendarError(f"Unsupported business day convention: {convention}")
