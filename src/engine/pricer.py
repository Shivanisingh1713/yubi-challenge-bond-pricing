"""Deterministic Decimal/Float64 bond pricer, YTM/Z-spread solvers, and binomial OAS lattice."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, getcontext
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from src.calendar.day_count import year_fraction, year_fraction_decimal
from src.domain.enums import BondType, Compounding, DayCountConvention
from src.domain.exceptions import ConvergenceError, InvalidTermSheetError
from src.domain.models import CashFlow, PricingResult, TermSheet
from src.market.yield_curve import YieldCurve
from src.schedule.generator import generate_cash_flows

# 28 significant digits guarantees sub-1e-20 numerical stability on 100Y schedules.
getcontext().prec = 28


def compute_accrued_interest(
    sheet: TermSheet,
    cash_flows: list[CashFlow],
    settlement_date: date,
) -> tuple[Decimal, Decimal]:
    """Return exact Decimal (accrued_value, accrued_pct_of_face) as of settlement_date."""
    if sheet.bond_type == BondType.ZERO_COUPON or settlement_date <= (sheet.dated_date or sheet.issue_date):
        return Decimal("0"), Decimal("0")
    if settlement_date >= sheet.maturity_date:
        return Decimal("0"), Decimal("0")

    freq_int = max(sheet.frequency.value, 1)
    for cf in cash_flows:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            accrued_dcf = year_fraction_decimal(
                d1=cf.accrual_start,
                d2=settlement_date,
                convention=sheet.day_count,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                frequency=freq_int,
                is_termination=False,
            )
            accrued_val = cf.notional_start * cf.coupon_rate * accrued_dcf
            accrued_pct = (accrued_val / sheet.face_value) * Decimal("100")
            return accrued_val, accrued_pct
    return Decimal("0"), Decimal("0")


def _discount_factor_yield_decimal(y: Decimal, t: Decimal, freq: int, compounding: Compounding) -> Decimal:
    if t <= Decimal("0"):
        return Decimal("1")
    if compounding == Compounding.CONTINUOUS:
        return (-y * t).exp()
    if compounding == Compounding.SIMPLE:
        return Decimal("1") / (Decimal("1") + y * t)
    f = Decimal(max(freq, 1))
    return (Decimal("1") + (y / f)) ** (-f * t)


def _discount_factor_yield_float(y: float, t: float, freq: int, compounding: Compounding) -> float:
    if t <= 0.0:
        return 1.0
    if compounding == Compounding.CONTINUOUS:
        return float(np.exp(-y * t))
    if compounding == Compounding.SIMPLE:
        return 1.0 / (1.0 + y * t)
    f = float(max(freq, 1))
    return float((1.0 + y / f) ** (-f * t))


def _time_to_payment_years(settlement_date: date, payment_date: date, day_count: DayCountConvention, freq: int) -> float:
    return year_fraction(
        d1=settlement_date,
        d2=payment_date,
        convention=day_count if day_count != DayCountConvention.ACT_ACT_ICMA else DayCountConvention.ACT_365F,
        frequency=max(freq, 1),
    )


def price_from_yield(
    sheet: TermSheet,
    settlement_date: date,
    ytm: float,
    compounding: Compounding = Compounding.PERIODIC,
    high_precision_decimal: bool = True,
    cash_flows: Optional[list[CashFlow]] = None,
) -> PricingResult:
    """Price a bond deterministically given an annualized yield-to-maturity."""
    if settlement_date > sheet.maturity_date:
        raise InvalidTermSheetError(
            f"settlement_date ({settlement_date}) cannot be after maturity_date ({sheet.maturity_date})."
        )

    cfs = cash_flows if cash_flows is not None else generate_cash_flows(sheet)
    future_cfs = [cf for cf in cfs if cf.payment_date > settlement_date]
    accrued_val_dec, accrued_pct_dec = compute_accrued_interest(sheet, cfs, settlement_date)
    freq_int = max(sheet.frequency.value, 1)

    if settlement_date == sheet.maturity_date:
        redemp_pct = float(sheet.redemption_pct)
        redemp_val = float(sheet.face_value * (sheet.redemption_pct / Decimal("100")))
        return PricingResult(
            bond_id=sheet.bond_id,
            settlement_date=settlement_date,
            dirty_price_pct=redemp_pct,
            clean_price_pct=redemp_pct,
            accrued_interest_pct=0.0,
            dirty_value=redemp_val,
            clean_value=redemp_val,
            accrued_value=0.0,
            ytm=ytm,
            decimal_clean_price_pct=f"{sheet.redemption_pct:.10f}",
            cash_flows=cfs,
        )

    y_dec = Decimal(str(ytm))
    pv_dec = Decimal("0")
    if high_precision_decimal:
        dc_time = (
            sheet.day_count
            if sheet.day_count != DayCountConvention.ACT_ACT_ICMA
            else DayCountConvention.ACT_365F
        )
        for cf in future_cfs:
            t_dec = year_fraction_decimal(settlement_date, cf.payment_date, dc_time, frequency=freq_int)
            df_dec = _discount_factor_yield_decimal(y_dec, t_dec, freq_int, compounding)
            pv_dec += cf.total_amount * df_dec
        dirty_val = float(pv_dec)
        dirty_pct_dec = (pv_dec / sheet.face_value) * Decimal("100")
        clean_pct_dec = dirty_pct_dec - accrued_pct_dec
        dirty_pct = float(dirty_pct_dec)
        clean_pct = float(clean_pct_dec)
        clean_val = float(pv_dec - accrued_val_dec)
        dec_str = f"{clean_pct_dec.quantize(Decimal('0.0000000001'))}"
    else:
        pv_flt = 0.0
        for cf in future_cfs:
            t_flt = _time_to_payment_years(settlement_date, cf.payment_date, sheet.day_count, freq_int)
            df_flt = _discount_factor_yield_float(ytm, t_flt, freq_int, compounding)
            pv_flt += float(cf.total_amount) * df_flt
        dirty_val = pv_flt
        dirty_pct = (pv_flt / float(sheet.face_value)) * 100.0
        clean_pct = dirty_pct - float(accrued_pct_dec)
        clean_val = pv_flt - float(accrued_val_dec)
        dec_str = None

    return PricingResult(
        bond_id=sheet.bond_id,
        settlement_date=settlement_date,
        dirty_price_pct=dirty_pct,
        clean_price_pct=clean_pct,
        accrued_interest_pct=float(accrued_pct_dec),
        dirty_value=dirty_val,
        clean_value=clean_val,
        accrued_value=float(accrued_val_dec),
        ytm=ytm,
        decimal_clean_price_pct=dec_str,
        cash_flows=cfs,
    )


def solve_ytm(
    sheet: TermSheet,
    settlement_date: date,
    clean_price_pct: float,
    compounding: Compounding = Compounding.PERIODIC,
    tol: float = 1e-12,
    max_iter: int = 50,
    cash_flows: Optional[list[CashFlow]] = None,
) -> float:
    """Solve annualized YTM using damped Newton-Raphson with Brentq safety fallback."""
    if clean_price_pct <= 0.0:
        raise ConvergenceError(f"clean_price_pct must be positive, got {clean_price_pct}.")
    if settlement_date >= sheet.maturity_date:
        raise InvalidTermSheetError("Cannot solve YTM on or after maturity_date.")

    cfs = cash_flows if cash_flows is not None else generate_cash_flows(sheet)
    future_cfs = [cf for cf in cfs if cf.payment_date > settlement_date]
    _, accrued_pct_dec = compute_accrued_interest(sheet, cfs, settlement_date)
    target_dirty_val = ((clean_price_pct + float(accrued_pct_dec)) / 100.0) * float(sheet.face_value)

    freq_int = max(sheet.frequency.value, 1)
    times = np.array(
        [_time_to_payment_years(settlement_date, cf.payment_date, sheet.day_count, freq_int) for cf in future_cfs],
        dtype=np.float64,
    )
    amounts = np.array([float(cf.total_amount) for cf in future_cfs], dtype=np.float64)

    def pv_and_deriv(y: float) -> tuple[float, float]:
        if compounding == Compounding.CONTINUOUS:
            dfs = np.exp(-y * times)
            pv = float(np.dot(amounts, dfs))
            dpv = float(-np.dot(amounts * times, dfs))
            return pv, dpv
        if compounding == Compounding.SIMPLE:
            denom = 1.0 + y * times
            dfs = 1.0 / denom
            pv = float(np.dot(amounts, dfs))
            dpv = float(-np.dot(amounts * times, dfs * dfs))
            return pv, dpv
        f = float(freq_int)
        base = 1.0 + y / f
        if base <= 1e-9:
            return float("inf"), float("-inf")
        dfs = np.power(base, -f * times)
        pv = float(np.dot(amounts, dfs))
        dpv = float(-np.dot(amounts * times, dfs) / base)
        return pv, dpv

    # Initial guess based on current yield approximation.
    y = float(sheet.coupon_rate) if sheet.coupon_rate > 0 else 0.06
    lower_bound = -0.95 * freq_int if compounding == Compounding.PERIODIC else -0.50

    for _ in range(max_iter):
        pv, dpv = pv_and_deriv(y)
        err = pv - target_dirty_val
        if abs(err) < tol * float(sheet.face_value):
            return float(y)
        if abs(dpv) < 1e-14:
            break
        step = err / dpv
        y_next = y - step
        if y_next <= lower_bound or y_next > 5.0:
            break
        y = y_next

    # Guaranteed bracketed Brentq fallback.
    low = max(-0.45, lower_bound + 1e-4)
    high = 2.50
    f_low = pv_and_deriv(low)[0] - target_dirty_val
    f_high = pv_and_deriv(high)[0] - target_dirty_val
    if f_low * f_high > 0:
        raise ConvergenceError(
            f"Unable to bracket YTM for clean_price_pct={clean_price_pct} (f_low={f_low}, f_high={f_high})."
        )
    return float(brentq(lambda x: pv_and_deriv(x)[0] - target_dirty_val, low, high, xtol=tol, rtol=tol))


def _curve_cash_flows(
    sheet: TermSheet,
    settlement_date: date,
    curve: YieldCurve,
) -> list[CashFlow]:
    if sheet.bond_type != BondType.FLOATING_RATE:
        return generate_cash_flows(sheet)

    freq_int = max(sheet.frequency.value, 1)

    def fwd_fn(d1: date, d2: date) -> Decimal:
        if d2 <= settlement_date:
            return sheet.coupon_rate
        t1 = (
            0.0
            if d1 <= settlement_date
            else _time_to_payment_years(settlement_date, d1, sheet.day_count, freq_int)
        )
        t2 = max(t1 + 1e-4, _time_to_payment_years(settlement_date, d2, sheet.day_count, freq_int))
        return Decimal(str(curve.forward_rate(t1, t2)))

    return generate_cash_flows(sheet, forward_rate_fn=fwd_fn)


def price_from_curve(
    sheet: TermSheet,
    settlement_date: date,
    curve: YieldCurve,
    z_spread_bps: float = 0.0,
) -> PricingResult:
    """Discount scheduled cash flows (including projected FRN coupons) on a zero curve + Z-spread."""
    if settlement_date > sheet.maturity_date:
        raise InvalidTermSheetError("settlement_date cannot exceed maturity_date.")

    cfs = _curve_cash_flows(sheet, settlement_date, curve)
    future_cfs = [cf for cf in cfs if cf.payment_date > settlement_date]
    accrued_val_dec, accrued_pct_dec = compute_accrued_interest(sheet, cfs, settlement_date)
    freq_int = max(sheet.frequency.value, 1)

    spread_dec = z_spread_bps / 10000.0
    times = np.array(
        [_time_to_payment_years(settlement_date, cf.payment_date, sheet.day_count, freq_int) for cf in future_cfs],
        dtype=np.float64,
    )
    amounts = np.array([float(cf.total_amount) for cf in future_cfs], dtype=np.float64)
    dfs = np.asarray(curve.discount_factor(times), dtype=np.float64) * np.exp(-spread_dec * times)
    dirty_val = float(np.dot(amounts, dfs))
    dirty_pct = (dirty_val / float(sheet.face_value)) * 100.0
    clean_pct = dirty_pct - float(accrued_pct_dec)
    clean_val = dirty_val - float(accrued_val_dec)

    ytm_val: Optional[float] = None
    if future_cfs and clean_pct > 0.0:
        try:
            ytm_val = solve_ytm(sheet, settlement_date, clean_pct, cash_flows=cfs)
        except ConvergenceError:
            ytm_val = None

    return PricingResult(
        bond_id=sheet.bond_id,
        settlement_date=settlement_date,
        dirty_price_pct=dirty_pct,
        clean_price_pct=clean_pct,
        accrued_interest_pct=float(accrued_pct_dec),
        dirty_value=dirty_val,
        clean_value=clean_val,
        accrued_value=float(accrued_val_dec),
        ytm=ytm_val,
        z_spread_bps=z_spread_bps,
        cash_flows=cfs,
    )


def solve_z_spread_bps(
    sheet: TermSheet,
    settlement_date: date,
    curve: YieldCurve,
    market_clean_price_pct: float,
) -> float:
    """Solve deterministic constant zero-volatility spread (bps) matching market clean price."""

    def diff(z_bps: float) -> float:
        return price_from_curve(sheet, settlement_date, curve, z_spread_bps=z_bps).clean_price_pct - market_clean_price_pct

    try:
        return float(brentq(diff, -2000.0, 5000.0, xtol=1e-8, rtol=1e-10))
    except ValueError as exc:
        raise ConvergenceError(
            f"Unable to bracket Z-spread for market_clean_price_pct={market_clean_price_pct}."
        ) from exc


def price_callable_lattice(
    sheet: TermSheet,
    settlement_date: date,
    curve: YieldCurve,
    volatility: float = 0.012,
    steps: int = 60,
    oas_bps: float = 0.0,
) -> PricingResult:
    """Price callable/puttable bonds via a curve-calibrated Ho-Lee recombining short-rate lattice."""
    cfs = generate_cash_flows(sheet)
    future_cfs = [cf for cf in cfs if cf.payment_date > settlement_date]
    accrued_val_dec, accrued_pct_dec = compute_accrued_interest(sheet, cfs, settlement_date)

    if not sheet.option_schedule or not future_cfs:
        return price_from_curve(sheet, settlement_date, curve, z_spread_bps=oas_bps)

    freq_int = max(sheet.frequency.value, 1)
    maturity_t = _time_to_payment_years(settlement_date, sheet.maturity_date, sheet.day_count, freq_int)
    if maturity_t <= 0.0:
        return price_from_curve(sheet, settlement_date, curve, z_spread_bps=oas_bps)

    dt = maturity_t / steps
    sqrt_dt = np.sqrt(dt)
    oas_dec = oas_bps / 10000.0

    # Map cash flows and option exercises onto discrete lattice time steps.
    cf_by_step: dict[int, float] = {}
    for cf in future_cfs:
        t_cf = _time_to_payment_years(settlement_date, cf.payment_date, sheet.day_count, freq_int)
        step_idx = min(steps, max(1, int(round(t_cf / dt))))
        cf_pct = (float(cf.total_amount) / float(sheet.face_value)) * 100.0
        cf_by_step[step_idx] = cf_by_step.get(step_idx, 0.0) + cf_pct

    # Track accrued interest along steps so clean call/put strike converts cleanly to dirty hurdle.
    accrued_by_step = np.zeros(steps + 1, dtype=np.float64)
    for k in range(steps + 1):
        t_k = k * dt
        for cf in future_cfs:
            t_s = (
                -_time_to_payment_years(cf.accrual_start, settlement_date, sheet.day_count, freq_int)
                if cf.accrual_start < settlement_date
                else _time_to_payment_years(settlement_date, cf.accrual_start, sheet.day_count, freq_int)
            )
            t_e = _time_to_payment_years(settlement_date, cf.accrual_end, sheet.day_count, freq_int)
            if t_s <= t_k < t_e and t_e > t_s:
                frac = (t_k - t_s) / (t_e - t_s)
                accrued_by_step[k] = frac * (float(cf.coupon_amount) / float(sheet.face_value)) * 100.0
                break

    call_strikes: dict[int, float] = {}
    put_strikes: dict[int, float] = {}
    for opt in sheet.option_schedule:
        if opt.exercise_date <= settlement_date:
            continue
        t_opt = _time_to_payment_years(settlement_date, opt.exercise_date, sheet.day_count, freq_int)
        step_idx = min(steps - 1, max(1, int(round(t_opt / dt))))
        dirty_strike = float(opt.price_pct) + float(accrued_by_step[step_idx])
        if opt.option_type == "CALL":
            call_strikes[step_idx] = min(call_strikes.get(step_idx, float("inf")), dirty_strike)
        else:
            put_strikes[step_idx] = max(put_strikes.get(step_idx, 0.0), dirty_strike)

    # Calibrate Ho-Lee drift theta_k sequentially using Arrow-Debreu state prices.
    state_prices = np.array([1.0], dtype=np.float64)
    short_rates_grid: list[np.ndarray] = []

    for k in range(steps):
        target_df = float(curve.discount_factor((k + 1) * dt)) * np.exp(-oas_dec * (k + 1) * dt)
        j_idx = np.arange(k + 1, dtype=np.float64)
        base_r = volatility * (2.0 * j_idx - k) * sqrt_dt

        # Solve scalar drift m_k such that sum(state_prices * exp(-(m_k + base_r)*dt)) == target_df
        weighted = float(np.sum(state_prices * np.exp(-base_r * dt)))
        m_k = -np.log(max(target_df, 1e-12) / max(weighted, 1e-12)) / dt
        r_k = m_k + base_r
        short_rates_grid.append(r_k)

        # Propagate Arrow-Debreu state prices with risk-neutral p = 0.5.
        next_states = np.zeros(k + 2, dtype=np.float64)
        step_dfs = np.exp(-r_k * dt)
        next_states[:-1] += 0.5 * state_prices * step_dfs
        next_states[1:] += 0.5 * state_prices * step_dfs
        state_prices = next_states

    # Backward induction for option-embedded value and option-free twin.
    v_opt = np.full(steps + 1, cf_by_step.get(steps, 0.0), dtype=np.float64)
    v_plain = np.full(steps + 1, cf_by_step.get(steps, 0.0), dtype=np.float64)

    for k in range(steps - 1, -1, -1):
        step_dfs = np.exp(-short_rates_grid[k] * dt)
        cont_opt = 0.5 * (v_opt[:-1] + v_opt[1:]) * step_dfs
        cont_plain = 0.5 * (v_plain[:-1] + v_plain[1:]) * step_dfs

        # Apply American/Bermudan exercise BEFORE adding coupon paid at step k (clean strike + accrued).
        if k in call_strikes:
            cont_opt = np.minimum(cont_opt, call_strikes[k])
        if k in put_strikes:
            cont_opt = np.maximum(cont_opt, put_strikes[k])

        cf_k = cf_by_step.get(k, 0.0)
        v_opt = cont_opt + cf_k
        v_plain = cont_plain + cf_k

    dirty_pct = float(v_opt[0])
    plain_dirty_pct = float(v_plain[0])
    option_val_pct = abs(plain_dirty_pct - dirty_pct)
    clean_pct = dirty_pct - float(accrued_pct_dec)
    dirty_val = (dirty_pct / 100.0) * float(sheet.face_value)
    clean_val = (clean_pct / 100.0) * float(sheet.face_value)

    return PricingResult(
        bond_id=sheet.bond_id,
        settlement_date=settlement_date,
        dirty_price_pct=dirty_pct,
        clean_price_pct=clean_pct,
        accrued_interest_pct=float(accrued_pct_dec),
        dirty_value=dirty_val,
        clean_value=clean_val,
        accrued_value=float(accrued_val_dec),
        oas_bps=oas_bps,
        option_value_pct=option_val_pct,
        cash_flows=cfs,
    )


def solve_oas_bps(
    sheet: TermSheet,
    settlement_date: date,
    curve: YieldCurve,
    market_clean_price_pct: float,
    volatility: float = 0.012,
    steps: int = 50,
) -> float:
    """Solve Option-Adjusted Spread (bps) matching market clean price on the lattice."""

    def diff(oas: float) -> float:
        return (
            price_callable_lattice(
                sheet=sheet,
                settlement_date=settlement_date,
                curve=curve,
                volatility=volatility,
                steps=steps,
                oas_bps=oas,
            ).clean_price_pct
            - market_clean_price_pct
        )

    try:
        return float(brentq(diff, -1500.0, 4000.0, xtol=1e-6, rtol=1e-8))
    except ValueError as exc:
        raise ConvergenceError(
            f"Unable to bracket OAS for market_clean_price_pct={market_clean_price_pct}."
        ) from exc
