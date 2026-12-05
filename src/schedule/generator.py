"""Deterministic coupon & amortization schedule generator with stub and EOM handling."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Callable, Optional

from src.calendar.business_day import add_months, get_calendar, is_end_of_month, roll_date
from src.calendar.day_count import year_fraction_decimal
from src.domain.enums import (
    AmortizationType,
    BondType,
    DayCountConvention,
    Frequency,
    StubConvention,
)
from src.domain.exceptions import InvalidTermSheetError
from src.domain.models import CashFlow, TermSheet


def _resolve_step_rate(sheet: TermSheet, period_start: date) -> Decimal:
    if not sheet.step_up_schedule:
        return sheet.coupon_rate
    rate = sheet.coupon_rate
    for entry in sorted(sheet.step_up_schedule, key=lambda x: x.effective_date):
        if entry.effective_date <= period_start:
            rate = entry.rate
        else:
            break
    return rate


def _roll_backward(
    start: date,
    end: date,
    months_step: int,
    preserve_eom: bool,
    long_stub: bool,
) -> list[tuple[date, date, bool]]:
    dates: list[date] = [end]
    k = 1
    while True:
        prev_d = add_months(end, -k * months_step, preserve_eom=preserve_eom)
        if prev_d <= start:
            break
        dates.append(prev_d)
        k += 1
    dates.append(start)
    dates.reverse()

    if len(dates) >= 3:
        first_len = (dates[1] - dates[0]).days
        expected_prev = add_months(dates[1], -months_step, preserve_eom=preserve_eom)
        is_irregular = dates[0] != expected_prev and first_len > 0
        if long_stub and is_irregular:
            dates.pop(1)

    periods: list[tuple[date, date, bool]] = []
    for i in range(len(dates) - 1):
        d1, d2 = dates[i], dates[i + 1]
        expected_prev = add_months(d2, -months_step, preserve_eom=preserve_eom)
        is_stub = (i == 0) and (d1 != expected_prev)
        periods.append((d1, d2, is_stub))
    return periods


def _roll_forward(
    start: date,
    end: date,
    months_step: int,
    preserve_eom: bool,
    long_stub: bool,
) -> list[tuple[date, date, bool]]:
    dates: list[date] = [start]
    k = 1
    while True:
        next_d = add_months(start, k * months_step, preserve_eom=preserve_eom)
        if next_d >= end:
            break
        dates.append(next_d)
        k += 1
    dates.append(end)

    if len(dates) >= 3:
        expected_last = add_months(dates[-2], months_step, preserve_eom=preserve_eom)
        is_irregular = dates[-1] != expected_last
        if long_stub and is_irregular:
            dates.pop(-2)

    periods: list[tuple[date, date, bool]] = []
    for i in range(len(dates) - 1):
        d1, d2 = dates[i], dates[i + 1]
        expected_next = add_months(d1, months_step, preserve_eom=preserve_eom)
        is_stub = (i == len(dates) - 2) and (d2 != expected_next)
        periods.append((d1, d2, is_stub))
    return periods


def generate_unadjusted_periods(sheet: TermSheet) -> list[tuple[date, date, bool]]:
    """Build unadjusted accrual (start, end, is_stub) periods honoring stubs and EOM."""
    eff_start = sheet.dated_date or sheet.issue_date
    end = sheet.maturity_date

    if sheet.bond_type == BondType.ZERO_COUPON or sheet.frequency == Frequency.ZERO:
        return [(eff_start, end, False)]

    months_step = 12 // sheet.frequency.value
    preserve_eom = sheet.end_of_month or (
        is_end_of_month(end) and sheet.stub_convention in (StubConvention.SHORT_FRONT, StubConvention.LONG_FRONT)
    )

    if sheet.first_coupon_date is not None:
        front_is_stub = (
            add_months(sheet.first_coupon_date, -months_step, preserve_eom=preserve_eom) != eff_start
        )
        periods = [(eff_start, sheet.first_coupon_date, front_is_stub)]
        if sheet.first_coupon_date < end:
            periods.extend(
                _roll_forward(
                    start=sheet.first_coupon_date,
                    end=end,
                    months_step=months_step,
                    preserve_eom=preserve_eom,
                    long_stub=sheet.stub_convention == StubConvention.LONG_BACK,
                )
            )
        return periods

    if sheet.penultimate_coupon_date is not None:
        periods = _roll_backward(
            start=eff_start,
            end=sheet.penultimate_coupon_date,
            months_step=months_step,
            preserve_eom=preserve_eom,
            long_stub=sheet.stub_convention == StubConvention.LONG_FRONT,
        )
        back_is_stub = (
            add_months(sheet.penultimate_coupon_date, months_step, preserve_eom=preserve_eom) != end
        )
        periods.append((sheet.penultimate_coupon_date, end, back_is_stub))
        return periods

    if sheet.stub_convention in (StubConvention.SHORT_FRONT, StubConvention.LONG_FRONT, StubConvention.NONE):
        periods = _roll_backward(
            start=eff_start,
            end=end,
            months_step=months_step,
            preserve_eom=preserve_eom,
            long_stub=sheet.stub_convention == StubConvention.LONG_FRONT,
        )
        if sheet.stub_convention == StubConvention.NONE and any(p[2] for p in periods):
            raise InvalidTermSheetError(
                "StubConvention.NONE selected but dates do not align cleanly with coupon frequency."
            )
        return periods

    return _roll_forward(
        start=eff_start,
        end=end,
        months_step=months_step,
        preserve_eom=preserve_eom,
        long_stub=sheet.stub_convention == StubConvention.LONG_BACK,
    )


def generate_cash_flows(
    sheet: TermSheet,
    forward_rate_fn: Optional[Callable[[date, date], Decimal]] = None,
) -> list[CashFlow]:
    """Generate deterministic cash-flow schedule with exact principal conservation."""
    calendar = get_calendar(sheet.calendar)
    periods = generate_unadjusted_periods(sheet)
    n_periods = len(periods)

    face = sheet.face_value
    redemption_factor = sheet.redemption_pct / Decimal("100")
    total_redemption = face * redemption_factor

    if sheet.bond_type == BondType.ZERO_COUPON or sheet.frequency == Frequency.ZERO:
        d1, d2, _ = periods[0]
        pay_d = roll_date(d2, sheet.business_day_convention, calendar)
        dcf = year_fraction_decimal(
            d1=d1,
            d2=d2,
            convention=sheet.day_count,
            frequency=1,
            is_termination=True,
        )
        return [
            CashFlow(
                period_index=1,
                accrual_start=d1,
                accrual_end=d2,
                payment_date=pay_d,
                day_count_fraction=dcf,
                coupon_rate=Decimal("0"),
                notional_start=face,
                coupon_amount=Decimal("0"),
                principal_amount=total_redemption,
                total_amount=total_redemption,
                is_stub=False,
            )
        ]

    months_step = 12 // sheet.frequency.value
    freq_int = sheet.frequency.value

    # Precompute custom amortization map keyed by period index.
    custom_prin: dict[int, Decimal] = {}
    if sheet.amortization_type == AmortizationType.CUSTOM and sheet.amortization_schedule:
        for item in sheet.amortization_schedule:
            matched_idx = n_periods - 1
            for idx, (p_start, p_end, _) in enumerate(periods):
                if p_start < item.payment_date <= p_end:
                    matched_idx = idx
                    break
            custom_prin[matched_idx] = custom_prin.get(matched_idx, Decimal("0")) + (
                face * item.principal_fraction
            )

    annuity_payment: Optional[Decimal] = None
    if sheet.amortization_type == AmortizationType.ANNUITY and sheet.coupon_rate > 0:
        r_per = sheet.coupon_rate / Decimal(freq_int)
        denom = Decimal("1") - (Decimal("1") + r_per) ** (-n_periods)
        annuity_payment = (face * r_per) / denom

    remaining_notional = face
    cash_flows: list[CashFlow] = []

    for idx, (p_start, p_end, is_stub) in enumerate(periods):
        is_last = idx == n_periods - 1
        pay_d = roll_date(p_end, sheet.business_day_convention, calendar)

        # Quasi-coupon reference period for ACT/ACT ICMA stubs.
        if is_stub and sheet.day_count == DayCountConvention.ACT_ACT_ICMA:
            if idx == 0:
                ref_start = add_months(p_end, -months_step, preserve_eom=sheet.end_of_month)
                ref_end = p_end
            else:
                ref_start = p_start
                ref_end = add_months(p_start, months_step, preserve_eom=sheet.end_of_month)
        else:
            ref_start = p_start
            ref_end = p_end

        dcf = year_fraction_decimal(
            d1=p_start,
            d2=p_end,
            convention=sheet.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=freq_int,
            is_termination=is_last,
        )

        if sheet.bond_type == BondType.FLOATING_RATE:
            index_rate = (
                forward_rate_fn(p_start, p_end)
                if forward_rate_fn is not None
                else sheet.coupon_rate
            )
            eff_rate = index_rate + (sheet.floating_spread_bps / Decimal("10000"))
            if sheet.floating_floor is not None:
                eff_rate = max(eff_rate, sheet.floating_floor)
            if sheet.floating_cap is not None:
                eff_rate = min(eff_rate, sheet.floating_cap)
        else:
            eff_rate = _resolve_step_rate(sheet, p_start)

        coupon_amt = remaining_notional * eff_rate * dcf

        if is_last:
            principal_amt = remaining_notional * redemption_factor
        elif sheet.amortization_type == AmortizationType.LINEAR:
            principal_amt = (face / Decimal(n_periods)).quantize(
                Decimal("0.00000001"), rounding=ROUND_HALF_UP
            )
            principal_amt = min(principal_amt, remaining_notional)
        elif sheet.amortization_type == AmortizationType.ANNUITY and annuity_payment is not None:
            principal_amt = max(Decimal("0"), annuity_payment - coupon_amt)
            principal_amt = min(principal_amt, remaining_notional)
        elif sheet.amortization_type == AmortizationType.CUSTOM:
            principal_amt = min(custom_prin.get(idx, Decimal("0")), remaining_notional)
        else:
            principal_amt = Decimal("0")

        total_amt = coupon_amt + principal_amt
        cash_flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start=p_start,
                accrual_end=p_end,
                payment_date=pay_d,
                day_count_fraction=dcf,
                coupon_rate=eff_rate,
                notional_start=remaining_notional,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                is_stub=is_stub,
            )
        )
        if is_last:
            remaining_notional = Decimal("0")
        else:
            remaining_notional -= principal_amt

    return cash_flows
