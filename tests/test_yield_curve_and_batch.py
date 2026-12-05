"""Unit and invariant tests for yield-curve bootstrapping, NSS fitting, and SIMD batch pricing."""

from datetime import date
from decimal import Decimal
import unittest

import numpy as np

from src.benchmark import build_synthetic_portfolio
from src.domain.exceptions import CurveCalibrationError
from src.domain.models import BenchmarkInstrument
from src.engine.batch import BatchBondPricer
from src.engine.pricer import price_from_curve, price_from_yield
from src.market.yield_curve import YieldCurve


class TestYieldCurveAndBatch(unittest.TestCase):
    """Verify exact benchmark repricing invariant, NSS calibration, and batch vs scalar parity."""

    def setUp(self) -> None:
        self.settle = date(2026, 6, 15)
        self.quotes = [
            BenchmarkInstrument(tenor_years=0.25, par_rate=0.0620, instrument_type="DEPOSIT"),
            BenchmarkInstrument(tenor_years=0.50, par_rate=0.0635, instrument_type="DEPOSIT"),
            BenchmarkInstrument(tenor_years=1.0, par_rate=0.0655, frequency=2, instrument_type="PAR_BOND"),
            BenchmarkInstrument(tenor_years=2.0, par_rate=0.0680, frequency=2, instrument_type="PAR_BOND"),
            BenchmarkInstrument(tenor_years=5.0, par_rate=0.0715, frequency=2, instrument_type="PAR_BOND"),
            BenchmarkInstrument(tenor_years=10.0, par_rate=0.0745, frequency=2, instrument_type="PAR_BOND"),
            BenchmarkInstrument(tenor_years=20.0, par_rate=0.0765, frequency=2, instrument_type="PAR_BOND"),
        ]

    def test_bootstrap_exact_par_repricing_invariant(self) -> None:
        curve = YieldCurve.bootstrap(self.settle, self.quotes, interpolation="LOG_LINEAR")
        for inst in self.quotes:
            if inst.instrument_type == "DEPOSIT":
                pv = (1.0 + inst.par_rate * inst.tenor_years) * float(curve.discount_factor(inst.tenor_years))
                self.assertAlmostEqual(pv, 1.0, places=12)
            else:
                dt = 1.0 / inst.frequency
                n_coupons = int(round(inst.tenor_years * inst.frequency))
                times = np.array([(k + 1) * dt for k in range(n_coupons)])
                dfs = np.asarray(curve.discount_factor(times))
                c = inst.par_rate * dt
                pv = float(np.sum(c * dfs) + dfs[-1])
                self.assertAlmostEqual(pv, 1.0, places=11, msg=f"Repricing error at tenor={inst.tenor_years}")

        # Discount factors must strictly decrease with positive rates.
        dfs = [n.discount_factor for n in curve.nodes()]
        self.assertEqual(dfs, sorted(dfs, reverse=True))

    def test_nss_parametric_fit_accuracy(self) -> None:
        curve = YieldCurve.bootstrap(self.settle, self.quotes)
        nodes = curve.nodes()
        fitted_curve, params = YieldCurve.fit_nss(
            self.settle,
            [n.tenor_years for n in nodes],
            [n.zero_rate for n in nodes],
        )
        for n in nodes:
            err_bps = abs(float(fitted_curve.zero_rate(n.tenor_years)) - n.zero_rate) * 10000.0
            self.assertLess(err_bps, 8.0)
        self.assertGreater(params.beta0, 0.0)

    def test_batch_simd_vs_scalar_decimal_parity(self) -> None:
        portfolio = build_synthetic_portfolio(120, seed=99)
        batch = BatchBondPricer(portfolio, self.settle)
        yields = np.linspace(0.055, 0.095, len(portfolio))
        summary = batch.price_by_yields(yields)

        for idx in range(0, len(portfolio), 5):
            scalar = price_from_yield(portfolio[idx], self.settle, float(yields[idx]), high_precision_decimal=True)
            self.assertAlmostEqual(scalar.clean_price_pct, float(summary.clean_prices_pct[idx]), places=8)
            self.assertAlmostEqual(scalar.dirty_price_pct, float(summary.dirty_prices_pct[idx]), places=8)

        # Curve batch parity check.
        curve = YieldCurve.bootstrap(self.settle, self.quotes)
        z_spreads = np.full(len(portfolio), 50.0)
        batch_c = batch.price_by_curve(curve, z_spreads_bps=z_spreads)
        for idx in range(0, len(portfolio), 10):
            scalar_c = price_from_curve(portfolio[idx], self.settle, curve, z_spread_bps=50.0)
            self.assertAlmostEqual(scalar_c.clean_price_pct, float(batch_c.clean_prices_pct[idx]), places=8)

    def test_invalid_curve_inputs_rejected(self) -> None:
        with self.assertRaises(CurveCalibrationError):
            YieldCurve(self.settle, [1.0, 1.0], [0.95, 0.90])
        with self.assertRaises(CurveCalibrationError):
            YieldCurve(self.settle, [1.0, 2.0], [0.95, -0.1])


if __name__ == "__main__":
    unittest.main()
