"""Price Elasticity of Demand engine: demand curves, market clearing, and proceeds optimization."""

from __future__ import annotations

from datetime import date
from typing import Callable

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src.domain.enums import ElasticityModelType
from src.domain.exceptions import ElasticityModelError
from src.domain.models import (
    ElasticityDemandSpec,
    ElasticityPoint,
    ElasticityResult,
    TermSheet,
)
from src.engine.greeks import compute_risk_metrics
from src.engine.pricer import solve_ytm
from src.schedule.generator import generate_cash_flows


def _build_demand_function(
    spec: ElasticityDemandSpec,
) -> tuple[Callable[[float], float], Callable[[float], float]]:
    """Return (demand_Q(P), point_price_elasticity_eps(P)) for the requested demand spec."""
    p0 = spec.reference_price_pct
    q0 = spec.reference_demand_notional

    if spec.model_type == ElasticityModelType.LOG_LINEAR:
        eps = spec.price_elasticity

        def q_fn(p: float) -> float:
            return float(q0 * ((max(p, 1e-6) / p0) ** eps))

        def eps_fn(p: float) -> float:
            return float(eps)

        return q_fn, eps_fn

    if spec.model_type == ElasticityModelType.LOGISTIC:
        q_max = spec.max_capacity_notional or (2.5 * q0)
        if q_max <= q0:
            raise ElasticityModelError(
                f"max_capacity_notional ({q_max}) must exceed reference_demand_notional ({q0})."
            )
        k = spec.steepness
        # Calibrate inflection point p_mid so Q(p0) == q0 exactly.
        p_mid = p0 - (1.0 / k) * float(np.log((q_max / q0) - 1.0))

        def q_fn(p: float) -> float:
            z = np.clip(k * (p - p_mid), -60.0, 60.0)
            return float(q_max / (1.0 + np.exp(z)))

        def eps_fn(p: float) -> float:
            q_val = q_fn(p)
            return float(-k * p * (1.0 - q_val / q_max))

        return q_fn, eps_fn

    # ORDER_BOOK: aggregate institutional limit bids Q(P) = sum(qty for bid_p >= P), smoothed linearly
    sorted_bids = sorted(spec.order_book_bids, key=lambda x: x[0])
    unique_prices: list[float] = []
    cum_qtys: list[float] = []
    running_total = sum(qty for _, qty in sorted_bids)
    if running_total <= 0.0:
        raise ElasticityModelError("Total order-book bid quantity must be positive.")

    # Build monotone non-increasing cumulative demand curve across bid levels.
    bid_map: dict[float, float] = {}
    for b_p, b_q in sorted_bids:
        if b_q < 0:
            raise ElasticityModelError("Order-book bid quantities cannot be negative.")
        bid_map[b_p] = bid_map.get(b_p, 0.0) + b_q

    distinct_p = sorted(bid_map.keys())
    cum_remaining = sum(bid_map.values())
    for p_lvl in distinct_p:
        unique_prices.append(p_lvl)
        cum_qtys.append(cum_remaining)
        cum_remaining -= bid_map[p_lvl]
    # Append tail zero above highest bid.
    unique_prices.append(distinct_p[-1] + 0.5)
    cum_qtys.append(0.0)

    p_arr = np.asarray(unique_prices, dtype=np.float64)
    q_arr = np.asarray(cum_qtys, dtype=np.float64)

    def q_fn(p: float) -> float:
        if p <= p_arr[0]:
            return float(q_arr[0])
        if p >= p_arr[-1]:
            return 0.0
        return float(np.interp(p, p_arr, q_arr))

    def eps_fn(p: float) -> float:
        dp = 0.05
        q_val = q_fn(p)
        if q_val <= 1e-9:
            return 0.0
        dq_dp = (q_fn(p + dp) - q_fn(p - dp)) / (2.0 * dp)
        return float((p / q_val) * dq_dp)

    return q_fn, eps_fn


def analyze_price_elasticity(
    sheet: TermSheet,
    settlement_date: date,
    spec: ElasticityDemandSpec,
    grid_points: int = 25,
) -> ElasticityResult:
    """Solve market-clearing bond price/yield, issuer revenue maximization, and demand frontier."""
    cfs = generate_cash_flows(sheet)
    q_fn, eps_fn = _build_demand_function(spec)

    supply = spec.target_supply_notional
    p_min, p_max = spec.min_price_pct, spec.max_price_pct

    q_low = q_fn(p_min)
    q_high = q_fn(p_max)

    if q_low < supply:
        # Undersubscribed even at minimum price floor: clear at min_price_pct.
        clearing_p = p_min
        is_feasible = False
    elif q_high >= supply:
        # Oversubscribed even at price ceiling: clear at max_price_pct.
        clearing_p = p_max
        is_feasible = True
    else:
        clearing_p = float(
            brentq(lambda p: q_fn(p) - supply, p_min, p_max, xtol=1e-9, rtol=1e-10)
        )
        is_feasible = True

    clearing_q = q_fn(clearing_p)
    clearing_ytm = solve_ytm(sheet, settlement_date, clearing_p, cash_flows=cfs)
    clearing_eps = eps_fn(clearing_p)
    clearing_risk = compute_risk_metrics(sheet, settlement_date, ytm=clearing_ytm, cash_flows=cfs)
    # Chain rule: (dQ/Q)/dy = ((dQ/Q)/(dP/P)) * ((dP/P)/dy) = eps_P * (-ModifiedDuration)
    clearing_yield_semi_eps = -clearing_eps * clearing_risk.modified_duration

    # Maximize constrained gross issuer proceeds: P/100 * min(Q(P), target_supply_notional)
    # or unconstrained book value P/100 * Q(P) across [p_min, p_max].
    def neg_unconstrained_proceeds(p: float) -> float:
        return -(p / 100.0) * q_fn(p)

    opt_res = minimize_scalar(
        neg_unconstrained_proceeds,
        bounds=(p_min, p_max),
        method="bounded",
        options={"xatol": 1e-6},
    )
    max_rev_p = float(opt_res.x)
    max_rev_ytm = solve_ytm(sheet, settlement_date, max_rev_p, cash_flows=cfs)
    max_rev_proceeds = float((max_rev_p / 100.0) * q_fn(max_rev_p))

    # Build clean price-demand-yield frontier.
    p_grid = np.linspace(p_min, p_max, grid_points)
    frontier: list[ElasticityPoint] = []
    for p_val in p_grid:
        p_f = float(p_val)
        q_f = q_fn(p_f)
        y_f = solve_ytm(sheet, settlement_date, p_f, cash_flows=cfs)
        eps_f = eps_fn(p_f)
        r_f = compute_risk_metrics(sheet, settlement_date, ytm=y_f, cash_flows=cfs)
        frontier.append(
            ElasticityPoint(
                price_pct=p_f,
                ytm=y_f,
                demand_notional=q_f,
                gross_proceeds=(p_f / 100.0) * min(q_f, supply),
                point_price_elasticity=eps_f,
                yield_semi_elasticity=-eps_f * r_f.modified_duration,
                subscription_ratio=q_f / supply,
            )
        )

    return ElasticityResult(
        model_type=spec.model_type,
        clearing_price_pct=clearing_p,
        clearing_ytm=clearing_ytm,
        clearing_demand_notional=clearing_q,
        clearing_subscription_ratio=clearing_q / supply,
        clearing_point_elasticity=clearing_eps,
        clearing_yield_semi_elasticity=clearing_yield_semi_eps,
        max_proceeds_price_pct=max_rev_p,
        max_proceeds_ytm=max_rev_ytm,
        max_gross_proceeds=max_rev_proceeds,
        clearing_gross_proceeds=(clearing_p / 100.0) * min(clearing_q, supply),
        is_feasible=is_feasible,
        frontier=frontier,
    )
