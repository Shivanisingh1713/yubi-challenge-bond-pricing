"""High-precision bond pricing, Greeks, vectorized batch, and elasticity engines."""

from src.engine.batch import BatchBondPricer, BatchPricingSummary
from src.engine.elasticity import analyze_price_elasticity
from src.engine.greeks import compute_risk_metrics
from src.engine.pricer import (
    compute_accrued_interest,
    price_callable_lattice,
    price_from_curve,
    price_from_yield,
    solve_oas_bps,
    solve_ytm,
    solve_z_spread_bps,
)

__all__ = [
    "BatchBondPricer",
    "BatchPricingSummary",
    "analyze_price_elasticity",
    "compute_accrued_interest",
    "compute_risk_metrics",
    "price_callable_lattice",
    "price_from_curve",
    "price_from_yield",
    "solve_oas_bps",
    "solve_ytm",
    "solve_z_spread_bps",
]
