"""Unit and invariant tests for complex term-sheet cash-flow schedule generation."""

from datetime import date
from decimal import Decimal
import unittest

from src.domain.enums import (
    AmortizationType,
    BondType,
    DayCountConvention,
    Frequency,
    StubConvention,
)
from src.domain.exceptions import InvalidTermSheetError
from src.domain.models import CustomAmortizationEntry, StepUpCoupon, TermSheet
from src.schedule.generator import generate_cash_flows


class TestScheduleGenerator(unittest.TestCase):
    """Verify stubs, amortization principal conservation, step-up coupons, and FRN bounds."""

    def test_short_front_and_long_back_stubs(self) -> None:
        s_front = TermSheet(
            bond_id="STUB-SF",
            issue_date=date(2025, 2, 10),
            maturity_date=date(2027, 6, 15),
            coupon_rate=Decimal("0.08"),
            frequency=Frequency.SEMI_ANNUAL,
            stub_convention=StubConvention.SHORT_FRONT,
        )
        cfs_sf = generate_cash_flows(s_front)
        self.assertTrue(cfs_sf[0].is_stub)
        self.assertEqual(cfs_sf[0].accrual_start, date(2025, 2, 10))
        self.assertEqual(cfs_sf[0].accrual_end, date(2025, 6, 15))
        self.assertFalse(cfs_sf[-1].is_stub)

        s_long_back = TermSheet(
            bond_id="STUB-LB",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 9, 10),
            coupon_rate=Decimal("0.08"),
            frequency=Frequency.SEMI_ANNUAL,
            stub_convention=StubConvention.LONG_BACK,
        )
        cfs_lb = generate_cash_flows(s_long_back)
        self.assertTrue(cfs_lb[-1].is_stub)
        self.assertGreater((cfs_lb[-1].accrual_end - cfs_lb[-1].accrual_start).days, 200)

    def test_amortizing_principal_conservation_invariant(self) -> None:
        for amort_type in (AmortizationType.LINEAR, AmortizationType.ANNUITY):
            sheet = TermSheet(
                bond_id=f"AMORT-{amort_type.value}",
                bond_type=BondType.AMORTIZING,
                amortization_type=amort_type,
                face_value=Decimal("100000.00"),
                issue_date=date(2025, 1, 15),
                maturity_date=date(2029, 1, 15),
                coupon_rate=Decimal("0.085"),
                frequency=Frequency.QUARTERLY,
                day_count=DayCountConvention.ACT_365F,
            )
            cfs = generate_cash_flows(sheet)
            total_principal = sum((cf.principal_amount for cf in cfs), Decimal("0"))
            self.assertAlmostEqual(float(total_principal), 100000.0, places=6)
            # Notional must monotonically decrease.
            notionals = [cf.notional_start for cf in cfs]
            self.assertEqual(notionals, sorted(notionals, reverse=True))

    def test_custom_amortization_and_step_up(self) -> None:
        sheet = TermSheet(
            bond_id="CUSTOM-STEP",
            bond_type=BondType.AMORTIZING,
            amortization_type=AmortizationType.CUSTOM,
            face_value=Decimal("1000.00"),
            issue_date=date(2025, 1, 1),
            maturity_date=date(2028, 1, 1),
            coupon_rate=Decimal("0.07"),
            frequency=Frequency.ANNUAL,
            amortization_schedule=[
                CustomAmortizationEntry(payment_date=date(2026, 1, 1), principal_fraction=Decimal("0.30")),
                CustomAmortizationEntry(payment_date=date(2027, 1, 1), principal_fraction=Decimal("0.30")),
            ],
            step_up_schedule=[
                StepUpCoupon(effective_date=date(2027, 1, 1), rate=Decimal("0.09")),
            ],
        )
        cfs = generate_cash_flows(sheet)
        self.assertEqual(len(cfs), 3)
        self.assertEqual(cfs[0].principal_amount, Decimal("300.00"))
        self.assertEqual(cfs[1].principal_amount, Decimal("300.00"))
        self.assertEqual(cfs[2].principal_amount, Decimal("400.00"))
        self.assertEqual(cfs[2].coupon_rate, Decimal("0.09"))

    def test_frn_cap_and_floor_clamping(self) -> None:
        sheet = TermSheet(
            bond_id="FRN-CAPFLOOR",
            bond_type=BondType.FLOATING_RATE,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2027, 1, 1),
            coupon_rate=Decimal("0.05"),
            floating_spread_bps=Decimal("100"),
            floating_floor=Decimal("0.055"),
            floating_cap=Decimal("0.085"),
            frequency=Frequency.SEMI_ANNUAL,
        )
        # Forward rate toggles low (0.02 -> 0.03 < floor) and high (0.10 -> 0.11 > cap).
        toggle = [Decimal("0.02"), Decimal("0.10"), Decimal("0.06"), Decimal("0.12")]
        idx_iter = iter(toggle)
        cfs = generate_cash_flows(sheet, forward_rate_fn=lambda _d1, _d2: next(idx_iter))
        self.assertEqual(cfs[0].coupon_rate, Decimal("0.055"))
        self.assertEqual(cfs[1].coupon_rate, Decimal("0.085"))
        self.assertEqual(cfs[2].coupon_rate, Decimal("0.070"))
        self.assertEqual(cfs[3].coupon_rate, Decimal("0.085"))

    def test_invalid_term_sheets_rejected(self) -> None:
        with self.assertRaises(InvalidTermSheetError):
            TermSheet(
                bond_id="BAD-DATES",
                issue_date=date(2026, 1, 1),
                maturity_date=date(2025, 1, 1),
                coupon_rate=Decimal("0.05"),
            )
        with self.assertRaises(InvalidTermSheetError):
            TermSheet(
                bond_id="BAD-CAP",
                bond_type=BondType.FLOATING_RATE,
                issue_date=date(2025, 1, 1),
                maturity_date=date(2028, 1, 1),
                floating_floor=Decimal("0.08"),
                floating_cap=Decimal("0.06"),
            )


if __name__ == "__main__":
    unittest.main()
