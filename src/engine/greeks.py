"""Analytical and finite-difference interest-rate risk sensitivities (Duration, Convexity, DV01, KRD)."""

from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np

from src.calendar.day_count import year_fraction
from src.domain.enums import Compounding, DayCountConvention
from src.domain.models import CashFlow, RiskMetrics, TermSheet
from src.market.yield_curve import YieldCurve
from src.engine.pricer import price_callable_lattice, price_from_curve, price_from_yield
from src.schedule.generator import generate_cash_flows

DEFAULT_KRD_PILLARS: tuple[tuple[str, float, float], ...] = (
    ("1Y", 1.0, 1.5),
    ("2Y", 2.0, 2.0),
    ("5Y", 5.0, 3.0),
    ("10Y", 10.0, 5.0),
    ("20Y", 20.0, 10.0),
    ("30Y", 30.0, 10.0),
)


def compute_risk_metrics(
    sheet: TermSheet,
    settlement_date: date,
    ytm: Optional[float] = None,
    curve: Optional[YieldCurve] = None,
    compounding: Compounding = Compounding.PERIODIC,
    bump_bps: float = 1.0,
    cash_flows: Optional[list[CashFlow]] = None,
) -> RiskMetrics:
    """Compute exact analytical Greeks (when option-free) and effective curve/lattice Greeks."""
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(sheet)
    future_cfs = [cf for cf in cfs if cf.payment_date > settlement_date]
    freq_int = max(sheet.frequency.value, 1)

    if not future_cfs or settlement_date >= sheet.maturity_date:
        return RiskMetrics(
            macaulay_duration=0.0,
            modified_duration=0.0,
            effective_duration=0.0,
            convexity=0.0,
            dv01_per_100=0.0,
            dv01_position=0.0,
            key_rate_durations={label: 0.0 for label, _, _ in DEFAULT_KRD_PILLARS},
        )

    dc_time = (
        sheet.day_count
        if sheet.day_count != DayCountConvention.ACT_ACT_ICMA
        else DayCountConvention.ACT_365F
    )
    times = np.array(
        [year_fraction(settlement_date, cf.payment_date, dc_time, frequency=freq_int) for cf in future_cfs],
        dtype=np.float64,
    )
    amounts = np.array([float(cf.total_amount) for cf in future_cfs], dtype=np.float64)

    eff_ytm = ytm if ytm is not None else (float(sheet.coupon_rate) if sheet.coupon_rate > 0 else 0.06)

    if compounding == Compounding.CONTINUOUS:
        dfs = np.exp(-eff_ytm * times)
        pvs = amounts * dfs
        total_pv = float(np.sum(pvs))
        mac_dur = float(np.sum(times * pvs) / total_pv)
        mod_dur = mac_dur
        convexity = float(np.sum((times ** 2) * pvs) / total_pv)
    elif compounding == Compounding.SIMPLE:
        dfs = 1.0 / (1.0 + eff_ytm * times)
        pvs = amounts * dfs
        total_pv = float(np.sum(pvs))
        mac_dur = float(np.sum(times * pvs) / total_pv)
        mod_dur = float(np.sum(times * amounts * (dfs ** 2)) / total_pv)
        convexity = float(np.sum(2.0 * (times ** 2) * amounts * (dfs ** 3)) / total_pv)
    else:
        f = float(freq_int)
        base = 1.0 + eff_ytm / f
        dfs = np.power(base, -f * times)
        pvs = amounts * dfs
        total_pv = float(np.sum(pvs))
        mac_dur = float(np.sum(times * pvs) / total_pv)
        mod_dur = mac_dur / base
        convexity = float(np.sum(times * (times + 1.0 / f) * pvs) / (total_pv * (base ** 2)))

    dy = bump_bps / 10000.0
    if curve is not None:
        if sheet.option_schedule:
            p0 = price_callable_lattice(sheet, settlement_date, curve).dirty_price_pct
            p_up = price_callable_lattice(sheet, settlement_date, curve.parallel_shift(bump_bps)).dirty_price_pct
            p_dn = price_callable_lattice(sheet, settlement_date, curve.parallel_shift(-bump_bps)).dirty_price_pct
        else:
            p0 = price_from_curve(sheet, settlement_date, curve).dirty_price_pct
            p_up = price_from_curve(sheet, settlement_date, curve.parallel_shift(bump_bps)).dirty_price_pct
            p_dn = price_from_curve(sheet, settlement_date, curve.parallel_shift(-bump_bps)).dirty_price_pct
        eff_dur = (p_dn - p_up) / (2.0 * p0 * dy)
        eff_conv = (p_dn - 2.0 * p0 + p_up) / (p0 * (dy ** 2))
        if sheet.option_schedule:
            convexity = eff_conv
        dv01_per_100 = (p_dn - p_up) / (2.0 * bump_bps)
        krd: dict[str, float] = {}
        for label, pillar, width in DEFAULT_KRD_PILLARS:
            c_up = curve.key_rate_shift(pillar=pillar, bps=bump_bps, width_years=width)
            c_dn = curve.key_rate_shift(pillar=pillar, bps=-bump_bps, width_years=width)
            pr_up = (
                price_callable_lattice(sheet, settlement_date, c_up).dirty_price_pct
                if sheet.option_schedule
                else price_from_curve(sheet, settlement_date, c_up).dirty_price_pct
            )
            pr_dn = (
                price_callable_lattice(sheet, settlement_date, c_dn).dirty_price_pct
                if sheet.option_schedule
                else price_from_curve(sheet, settlement_date, c_dn).dirty_price_pct
            )
            krd[label] = (pr_dn - pr_up) / (2.0 * p0 * dy)
    else:
        p0 = price_from_yield(sheet, settlement_date, eff_ytm, compounding, False, cfs).dirty_price_pct
        p_up = price_from_yield(sheet, settlement_date, eff_ytm + dy, compounding, False, cfs).dirty_price_pct
        p_dn = price_from_yield(sheet, settlement_date, eff_ytm - dy, compounding, False, cfs).dirty_price_pct
        eff_dur = (p_dn - p_up) / (2.0 * p0 * dy)
        dv01_per_100 = mod_dur * p0 * 1e-4
        krd = {}

    dv01_position = (dv01_per_100 / 100.0) * float(sheet.face_value)

    return RiskMetrics(
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        effective_duration=eff_dur,
        convexity=convexity,
        dv01_per_100=dv01_per_100,
        dv01_position=dv01_position,
        key_rate_durations=krd,
    )
