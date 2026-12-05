"""Unit and numerical-parity tests for bond pricing, YTM/Z-spread/OAS solvers, and Greeks."""

from datetime import date
from decimal import Decimal
import unittest

from src.domain.enums import BondType, Compounding, DayCountConvention, Frequency
from src.domain.models import BenchmarkInstrument, CallPutScheduleEntry, TermSheet
from src.engine.greeks import compute_risk_metrics
from src.engine.pricer import (
    price_callable_lattice,
    price_from_curve,
    price_from_yield,
    solve_oas_bps,
    solve_ytm,
    solve_z_spread_bps,
)
from src.market.yield_curve import YieldCurve


class TestPricingAndGreeks(unittest.TestCase):
    """Validate pricing identities, solver round-trips, lattice option bounds, and Greeks parity."""

    def setUp(self) -> None:
        self.settle = date(2026, 6, 15)
        self.bullet = TermSheet(
            bond_id="TEST-BULLET-10Y",
            bond_type=BondType.FIXED_BULLET,
            face_value=Decimal("1000.00"),
            issue_date=date(2024, 6, 15),
            maturity_date=date(2034, 6, 15),
            coupon_rate=Decimal("0.0750"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
        )
        self.curve = YieldCurve.bootstrap(
            self.settle,
            [
                BenchmarkInstrument(tenor_years=0.5, par_rate=0.065, instrument_type="DEPOSIT"),
                BenchmarkInstrument(tenor_years=1.0, par_rate=0.067, frequency=2, instrument_type="PAR_BOND"),
                BenchmarkInstrument(tenor_years=2.0, par_rate=0.069, frequency=2, instrument_type="PAR_BOND"),
                BenchmarkInstrument(tenor_years=5.0, par_rate=0.072, frequency=2, instrument_type="PAR_BOND"),
                BenchmarkInstrument(tenor_years=10.0, par_rate=0.075, frequency=2, instrument_type="PAR_BOND"),
            ],
        )

    def test_dirty_equals_clean_plus_accrued_and_par_identity(self) -> None:
        # On a coupon payment date with YTM == coupon_rate, clean price == 100 and accrued == 0.
        res = price_from_yield(self.bullet, self.settle, ytm=0.0750, high_precision_decimal=True)
        self.assertAlmostEqual(res.dirty_price_pct, res.clean_price_pct + res.accrued_interest_pct, places=10)
        self.assertAlmostEqual(res.accrued_interest_pct, 0.0, places=8)
        self.assertAlmostEqual(res.clean_price_pct, 100.0, places=2)

        # Mid-period settlement: accrued > 0 and dirty = clean + accrued holds strictly.
        mid_settle = date(2026, 9, 15)
        res_mid = price_from_yield(self.bullet, mid_settle, ytm=0.0750, high_precision_decimal=True)
        self.assertGreater(res_mid.accrued_interest_pct, 1.5)
        self.assertAlmostEqual(res_mid.dirty_price_pct, res_mid.clean_price_pct + res_mid.accrued_interest_pct, places=10)

    def test_ytm_and_z_spread_round_trip(self) -> None:
        for y in (0.045, 0.075, 0.1125):
            res = price_from_yield(self.bullet, date(2026, 8, 10), ytm=y)
            y_solved = solve_ytm(self.bullet, date(2026, 8, 10), res.clean_price_pct)
            self.assertAlmostEqual(y_solved, y, places=10)

        res_c = price_from_curve(self.bullet, self.settle, self.curve, z_spread_bps=125.0)
        z_solved = solve_z_spread_bps(self.bullet, self.settle, self.curve, res_c.clean_price_pct)
        self.assertAlmostEqual(z_solved, 125.0, places=6)

    def test_analytical_vs_numerical_greeks_parity(self) -> None:
        settle_mid = date(2026, 8, 20)
        ytm = 0.078
        risk = compute_risk_metrics(self.bullet, settle_mid, ytm=ytm, bump_bps=0.5)
        # Effective duration from finite differences must match analytical Modified Duration.
        self.assertAlmostEqual(risk.modified_duration, risk.effective_duration, places=5)
        self.assertGreater(risk.macaulay_duration, risk.modified_duration)
        self.assertGreater(risk.convexity, 0.0)

        # Finite-difference convexity check:
        dy = 0.0005
        p0 = price_from_yield(self.bullet, settle_mid, ytm, Compounding.PERIODIC, False).dirty_price_pct
        p_up = price_from_yield(self.bullet, settle_mid, ytm + dy, Compounding.PERIODIC, False).dirty_price_pct
        p_dn = price_from_yield(self.bullet, settle_mid, ytm - dy, Compounding.PERIODIC, False).dirty_price_pct
        fd_conv = (p_dn - 2.0 * p0 + p_up) / (p0 * (dy ** 2))
        self.assertAlmostEqual(risk.convexity, fd_conv, places=2)

    def test_callable_and_puttable_dominance_and_oas(self) -> None:
        callable_bond = TermSheet(
            bond_id="CALLABLE-1",
            bond_type=BondType.CALLABLE,
            face_value=Decimal("1000.00"),
            issue_date=date(2024, 6, 15),
            maturity_date=date(2034, 6, 15),
            coupon_rate=Decimal("0.0850"),
            frequency=Frequency.SEMI_ANNUAL,
            option_schedule=[
                CallPutScheduleEntry(exercise_date=date(2028, 6, 15), price_pct=Decimal("100.0"), option_type="CALL"),
                CallPutScheduleEntry(exercise_date=date(2030, 6, 15), price_pct=Decimal("100.0"), option_type="CALL"),
            ],
        )
        puttable_bond = callable_bond.model_copy(
            update={
                "bond_id": "PUTTABLE-1",
                "bond_type": BondType.PUTTABLE,
                "coupon_rate": Decimal("0.0620"),
                "option_schedule": [
                    CallPutScheduleEntry(exercise_date=date(2028, 6, 15), price_pct=Decimal("100.0"), option_type="PUT"),
                ],
            }
        )
        plain_for_call = callable_bond.model_copy(update={"bond_type": BondType.FIXED_BULLET, "option_schedule": []})
        plain_for_put = puttable_bond.model_copy(update={"bond_type": BondType.FIXED_BULLET, "option_schedule": []})

        p_plain_c = price_from_curve(plain_for_call, self.settle, self.curve).clean_price_pct
        res_call = price_callable_lattice(callable_bond, self.settle, self.curve, volatility=0.015, steps=50)
        # Callable bond cannot be worth more than its option-free twin.
        self.assertLessEqual(res_call.clean_price_pct, p_plain_c + 1e-4)
        self.assertGreater(res_call.option_value_pct, 0.0)

        p_plain_p = price_from_curve(plain_for_put, self.settle, self.curve).clean_price_pct
        res_put = price_callable_lattice(puttable_bond, self.settle, self.curve, volatility=0.015, steps=50)
        # Puttable bond cannot be worth less than its option-free twin.
        self.assertGreaterEqual(res_put.clean_price_pct, p_plain_p - 1e-4)

        oas = solve_oas_bps(callable_bond, self.settle, self.curve, res_call.clean_price_pct, volatility=0.015, steps=50)
        self.assertAlmostEqual(oas, 0.0, places=3)

    def test_pull_to_par_at_maturity(self) -> None:
        res_mat = price_from_yield(self.bullet, self.bullet.maturity_date, ytm=0.09)
        self.assertEqual(res_mat.clean_price_pct, 100.0)
        self.assertEqual(res_mat.dirty_price_pct, 100.0)
        self.assertEqual(res_mat.accrued_interest_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
