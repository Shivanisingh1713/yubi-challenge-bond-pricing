"""High-precision ISDA and ICMA day-count fraction implementations."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from src.calendar.business_day import is_end_of_month
from src.domain.enums import DayCountConvention
from src.domain.exceptions import InvalidTermSheetError


def is_leap_year(year: int) -> bool:
    """Return True if year is a Gregorian leap year."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _act_act_isda_decimal(d1: date, d2: date) -> Decimal:
    if d1 == d2:
        return Decimal("0")
    if d1.year == d2.year:
        basis = Decimal("366") if is_leap_year(d1.year) else Decimal("365")
        return Decimal((d2 - d1).days) / basis

    # Partition strictly by Jan 1 boundaries so partition additivity holds identically.
    total = Decimal("0")
    first_year_end = date(d1.year + 1, 1, 1)
    basis_start = Decimal("366") if is_leap_year(d1.year) else Decimal("365")
    total += Decimal((first_year_end - d1).days) / basis_start

    for yr in range(d1.year + 1, d2.year):
        total += Decimal("1")

    last_year_start = date(d2.year, 1, 1)
    basis_end = Decimal("366") if is_leap_year(d2.year) else Decimal("365")
    total += Decimal((d2 - last_year_start).days) / basis_end
    return total


def _thirty_360_us_decimal(d1: date, d2: date) -> Decimal:
    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day

    feb_eom_1 = m1 == 2 and is_end_of_month(d1)
    feb_eom_2 = m2 == 2 and is_end_of_month(d2)
    if feb_eom_1 and feb_eom_2:
        day2 = 30
    if feb_eom_1:
        day1 = 30
    if day2 == 31 and day1 >= 30:
        day2 = 30
    if day1 == 31:
        day1 = 30

    days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)
    return Decimal(days_360) / Decimal("360")


def _thirty_e_360_decimal(d1: date, d2: date) -> Decimal:
    day1 = 30 if d1.day == 31 else d1.day
    day2 = 30 if d2.day == 31 else d2.day
    days_360 = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
    return Decimal(days_360) / Decimal("360")


def _thirty_e_360_isda_decimal(d1: date, d2: date, is_termination: bool = False) -> Decimal:
    day1 = 30 if (d1.day == 31 or (d1.month == 2 and is_end_of_month(d1))) else d1.day
    if d2.day == 31 or (not is_termination and d2.month == 2 and is_end_of_month(d2)):
        day2 = 30
    else:
        day2 = d2.day
    days_360 = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
    return Decimal(days_360) / Decimal("360")


def year_fraction_decimal(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 2,
    is_termination: bool = False,
) -> Decimal:
    """Compute exact Decimal day-count fraction between d1 (inclusive) and d2 (exclusive)."""
    if d2 < d1:
        raise InvalidTermSheetError(f"Day-count end date {d2} precedes start date {d1}.")
    if d1 == d2:
        return Decimal("0")

    if convention == DayCountConvention.ACT_360:
        return Decimal((d2 - d1).days) / Decimal("360")
    if convention == DayCountConvention.ACT_365F:
        return Decimal((d2 - d1).days) / Decimal("365")
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda_decimal(d1, d2)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        r_start = ref_start or d1
        r_end = ref_end or d2
        ref_days = (r_end - r_start).days
        if ref_days <= 0 or frequency <= 0:
            raise InvalidTermSheetError("ACT/ACT_ICMA requires positive reference period and frequency.")
        return Decimal((d2 - d1).days) / Decimal(frequency * ref_days)
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us_decimal(d1, d2)
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360_decimal(d1, d2)
    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda_decimal(d1, d2, is_termination=is_termination)

    raise InvalidTermSheetError(f"Unsupported day-count convention: {convention}")


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 2,
    is_termination: bool = False,
) -> float:
    """Float64 wrapper over exact Decimal day-count fraction."""
    return float(
        year_fraction_decimal(
            d1=d1,
            d2=d2,
            convention=convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            is_termination=is_termination,
        )
    )
