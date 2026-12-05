"""Adversarial property-based & stress-test invariants across randomized term sheets."""

from datetime import date, timedelta
from decimal import Decimal
import unittest

import numpy as np

from src.domain.enums import (
    AmortizationType,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubConvention,
)
from src.domain.models import TermSheet
from src.engine.greeks import compute_risk_metrics
from src.engine.pricer import price_from_yield, solve_ytm
from src.schedule.generator import generate_cash_flows


class TestAdversarialInvariants(unittest.TestCase):
    """Randomized out-of-sample stress testing of mathematical & financial invariants."""

    def test_randomized_term_sheet_invariants(self) -> None:
        rng = np.random.default_rng(20261205)
        conventions = list(DayCountConvention)
        freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
        stubs = [StubConvention.SHORT_FRONT, StubConvention.LONG_FRONT, StubConvention.SHORT_BACK, StubConvention.LONG_BACK]
        bdcs = list(BusinessDayConvention)

        for idx in range(150):
            issue = date(2023, 1, 1) + timedelta(days=int(rng.integers(0, 600)))
            tenor_days = int(rng.integers(450, 5000))
            maturity = issue + timedelta(days=tenor_days)
            settle = issue + timedelta(days=int(rng.integers(1, tenor_days - 30)))
            coupon = Decimal(str(round(float(rng.uniform(0.01, 0.14)), 4)))
            face = Decimal(str(int(rng.choice([100, 1000, 10000, 100000]))))
            is_amort = (idx % 4 == 0)

            sheet = TermSheet(
                bond_id=f"ADV-{idx:03d}",
                bond_type=BondType.AMORTIZING if is_amort else BondType.FIXED_BULLET,
                amortization_type=AmortizationType.LINEAR if is_amort else AmortizationType.NONE,
                face_value=face,
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=coupon,
                frequency=freqs[int(rng.integers(0, len(freqs)))],
                day_count=conventions[int(rng.integers(0, len(conventions)))],
                business_day_convention=bdcs[int(rng.integers(0, len(bdcs)))],
                stub_convention=stubs[int(rng.integers(0, len(stubs)))],
                end_of_month=bool(idx % 3 == 0),
            )
            cfs = generate_cash_flows(sheet)

            # Invariant 1: Exact principal conservation across schedule.
            total_prin = sum((cf.principal_amount for cf in cfs), Decimal("0"))
            self.assertAlmostEqual(float(total_prin), float(face), places=5)

            # Invariant 2: Strict price-yield monotonicity & positive convexity (including negative rate regime).
            y_low, y_mid, y_high = -0.005, 0.065, 0.165
            p_low = price_from_yield(sheet, settle, y_low, high_precision_decimal=False, cash_flows=cfs)
            p_mid = price_from_yield(sheet, settle, y_mid, high_precision_decimal=True, cash_flows=cfs)
            p_high = price_from_yield(sheet, settle, y_high, high_precision_decimal=False, cash_flows=cfs)

            self.assertGreater(p_low.dirty_price_pct, p_mid.dirty_price_pct)
            self.assertGreater(p_mid.dirty_price_pct, p_high.dirty_price_pct)

            # Invariant 3: Dirty == Clean + Accrued identically.
            self.assertAlmostEqual(
                p_mid.dirty_price_pct,
                p_mid.clean_price_pct + p_mid.accrued_interest_pct,
                places=9,
            )

            # Invariant 4: Positive convexity & Macaulay > Modified duration for positive yields.
            risk = compute_risk_metrics(sheet, settle, ytm=y_mid, cash_flows=cfs)
            self.assertGreater(risk.convexity, 0.0)
            self.assertGreater(risk.macaulay_duration, risk.modified_duration)

            # Invariant 5: YTM round-trip accuracy < 1e-8.
            y_rec = solve_ytm(sheet, settle, p_mid.clean_price_pct, cash_flows=cfs)
            self.assertAlmostEqual(y_rec, y_mid, places=8)


if __name__ == "__main__":
    unittest.main()
