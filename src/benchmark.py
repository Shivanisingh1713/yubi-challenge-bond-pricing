"""Reproducible latency, throughput, and Decimal-parity benchmarking suite."""

from __future__ import annotations

import platform
import statistics
import time
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import numpy as np

from src.domain.enums import AmortizationType, BondType, DayCountConvention, Frequency
from src.domain.models import BenchmarkInstrument, TermSheet
from src.engine.batch import BatchBondPricer
from src.engine.pricer import price_from_yield
from src.market.yield_curve import YieldCurve


def build_synthetic_portfolio(n_bonds: int, seed: int = 42) -> list[TermSheet]:
    """Generate a deterministic heterogeneous portfolio of N fixed-income instruments."""
    rng = np.random.default_rng(seed)
    issue_base = date(2025, 1, 15)
    conventions = [
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
    ]
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    portfolio: list[TermSheet] = []

    for idx in range(n_bonds):
        tenor_years = int(rng.integers(2, 16))
        coupon = round(float(rng.uniform(0.055, 0.105)), 4)
        freq = freqs[int(rng.integers(0, len(freqs)))]
        dc = conventions[int(rng.integers(0, len(conventions)))]
        is_amort = (idx % 5 == 0)
        portfolio.append(
            TermSheet(
                bond_id=f"SYNTH-{idx:05d}",
                currency="INR",
                bond_type=BondType.AMORTIZING if is_amort else BondType.FIXED_BULLET,
                amortization_type=AmortizationType.LINEAR if is_amort else AmortizationType.NONE,
                face_value=Decimal("1000.00"),
                issue_date=issue_base,
                maturity_date=issue_base + timedelta(days=365 * tenor_years + 3),
                coupon_rate=Decimal(str(coupon)),
                frequency=freq,
                day_count=dc,
            )
        )
    return portfolio


def run_benchmarks(n_batch: int = 5000, iterations: int = 25) -> dict[str, Any]:
    """Measure scalar Decimal latency, vectorized batch throughput, and curve bootstrapping speed."""
    settle = date(2026, 6, 15)
    portfolio = build_synthetic_portfolio(n_batch, seed=2026)
    yields = np.linspace(0.06, 0.095, n_batch)

    # 1. Scalar high-precision Decimal pricing latency.
    scalar_latencies_us: list[float] = []
    for i in range(200):
        sheet = portfolio[i % len(portfolio)]
        t0 = time.perf_counter_ns()
        _ = price_from_yield(sheet, settle, float(yields[i % len(yields)]), high_precision_decimal=True)
        scalar_latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)

    # 2. Vectorized BatchBondPricer pack + valuation throughput.
    t_pack0 = time.perf_counter()
    batch_pricer = BatchBondPricer(portfolio, settle)
    pack_ms = (time.perf_counter() - t_pack0) * 1000.0

    # Warm-up
    _ = batch_pricer.price_by_yields(yields)

    batch_times_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        summary = batch_pricer.price_by_yields(yields)
        batch_times_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    # 3. Verify Decimal vs Float64 SIMD parity on first 50 bonds.
    max_parity_diff_pct = 0.0
    for i in range(min(50, n_batch)):
        dec_res = price_from_yield(portfolio[i], settle, float(yields[i]), high_precision_decimal=True)
        diff = abs(dec_res.clean_price_pct - float(summary.clean_prices_pct[i]))
        if diff > max_parity_diff_pct:
            max_parity_diff_pct = diff

    # 4. Curve bootstrapping speed + repricing residual.
    quotes = [
        BenchmarkInstrument(tenor_years=0.25, par_rate=0.0625, instrument_type="DEPOSIT"),
        BenchmarkInstrument(tenor_years=0.50, par_rate=0.0640, instrument_type="DEPOSIT"),
        BenchmarkInstrument(tenor_years=1.0, par_rate=0.0660, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=2.0, par_rate=0.0685, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=3.0, par_rate=0.0700, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=5.0, par_rate=0.0725, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=7.0, par_rate=0.0740, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=10.0, par_rate=0.0755, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=20.0, par_rate=0.0770, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=30.0, par_rate=0.0775, frequency=2, instrument_type="PAR_BOND"),
    ]
    boot_times_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        _ = YieldCurve.bootstrap(settle, quotes)
        boot_times_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    median_batch_ms = statistics.median(batch_times_ms)
    p95_batch_ms = float(np.percentile(batch_times_ms, 95))
    p99_batch_ms = float(np.percentile(batch_times_ms, 99))
    throughput_bps = n_batch / (median_batch_ms / 1000.0)

    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os_cpu_count(),
            "n_batch": n_batch,
            "max_cash_flows_per_bond": batch_pricer.max_flows,
        },
        "scalar_decimal_latency_us": {
            "p50": round(statistics.median(scalar_latencies_us), 2),
            "p95": round(float(np.percentile(scalar_latencies_us, 95)), 2),
            "p99": round(float(np.percentile(scalar_latencies_us, 99)), 2),
        },
        "batch_simd_valuation": {
            "schedule_pack_ms": round(pack_ms, 2),
            "p50_ms": round(median_batch_ms, 3),
            "p95_ms": round(p95_batch_ms, 3),
            "p99_ms": round(p99_batch_ms, 3),
            "throughput_bonds_per_sec": int(round(throughput_bps)),
        },
        "curve_bootstrap_ms": {
            "p50": round(statistics.median(boot_times_ms), 3),
            "p95": round(float(np.percentile(boot_times_ms, 95)), 3),
        },
        "decimal_vs_batch_max_diff_pct": max_parity_diff_pct,
    }


def os_cpu_count() -> int:
    import os
    return os.cpu_count() or 1
