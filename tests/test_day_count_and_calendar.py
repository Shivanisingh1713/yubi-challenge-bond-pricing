"""Unit and invariant tests for day-count conventions and holiday calendars."""

from datetime import date
from decimal import Decimal
import unittest

from src.calendar.business_day import add_months, get_calendar, roll_date
from src.calendar.day_count import year_fraction, year_fraction_decimal
from src.domain.enums import BusinessDayConvention, DayCountConvention
from src.domain.exceptions import CalendarError, InvalidTermSheetError


class TestDayCountAndCalendar(unittest.TestCase):
    """Verify ISDA/ICMA day-count accuracy, partition additivity, and business-day rolls."""

    def test_act_360_and_act_365f(self) -> None:
        d1, d2 = date(2025, 1, 1), date(2025, 7, 1)
        self.assertEqual((d2 - d1).days, 181)
        self.assertEqual(year_fraction_decimal(d1, d2, DayCountConvention.ACT_360), Decimal("181") / Decimal("360"))
        self.assertEqual(year_fraction_decimal(d1, d2, DayCountConvention.ACT_365F), Decimal("181") / Decimal("365"))

    def test_act_act_isda_leap_boundary(self) -> None:
        # 2024 is leap (366), 2025 is non-leap (365).
        d1 = date(2024, 12, 1)
        d2 = date(2025, 2, 1)
        expected = Decimal("31") / Decimal("366") + Decimal("31") / Decimal("365")
        actual = year_fraction_decimal(d1, d2, DayCountConvention.ACT_ACT_ISDA)
        self.assertEqual(actual, expected)

    def test_partition_additivity_invariant(self) -> None:
        d1, d2, d3 = date(2023, 11, 15), date(2024, 2, 29), date(2025, 3, 1)
        for conv in (DayCountConvention.ACT_360, DayCountConvention.ACT_365F, DayCountConvention.ACT_ACT_ISDA):
            lhs = year_fraction_decimal(d1, d3, conv)
            rhs = year_fraction_decimal(d1, d2, conv) + year_fraction_decimal(d2, d3, conv)
            self.assertAlmostEqual(float(lhs), float(rhs), places=14, msg=f"Additivity failed for {conv}")

    def test_thirty_360_variants(self) -> None:
        d1 = date(2024, 2, 29)  # Leap Feb EOM
        d2 = date(2024, 3, 31)
        us = year_fraction(d1, d2, DayCountConvention.THIRTY_360_US)
        eu = year_fraction(d1, d2, DayCountConvention.THIRTY_E_360)
        eu_isda = year_fraction(d1, d2, DayCountConvention.THIRTY_E_360_ISDA)
        self.assertAlmostEqual(us, 30.0 / 360.0, places=12)
        self.assertAlmostEqual(eu, (30.0 + (30.0 - 29.0)) / 360.0, places=12)
        self.assertAlmostEqual(eu_isda, 30.0 / 360.0, places=12)

    def test_act_act_icma_stub(self) -> None:
        # Short front stub: 90 days inside a 181-day semi-annual reference period.
        dcf = year_fraction_decimal(
            d1=date(2025, 3, 1),
            d2=date(2025, 5, 30),
            convention=DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2024, 11, 30),
            ref_end=date(2025, 5, 30),
            frequency=2,
        )
        self.assertEqual(dcf, Decimal("90") / Decimal(2 * 181))

    def test_holiday_and_modified_following(self) -> None:
        cal = get_calendar("IN_MUMBAI")
        # 2026-08-15 is Saturday AND Independence Day; 2026-08-16 is Sunday -> Monday Aug 17.
        self.assertEqual(
            roll_date(date(2026, 8, 15), BusinessDayConvention.MODIFIED_FOLLOWING, cal),
            date(2026, 8, 17),
        )
        # 2026-10-31 is Saturday; Following is Nov 1 (new month), so Modified Following rolls back to Oct 30.
        self.assertEqual(
            roll_date(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING, cal),
            date(2026, 10, 30),
        )

    def test_eom_month_addition_and_invalid_inputs(self) -> None:
        self.assertEqual(add_months(date(2024, 2, 29), 6, preserve_eom=True), date(2024, 8, 31))
        with self.assertRaises(InvalidTermSheetError):
            year_fraction(date(2025, 5, 1), date(2025, 4, 1), DayCountConvention.ACT_365F)
        with self.assertRaises(CalendarError):
            get_calendar("UNKNOWN_CAL")


if __name__ == "__main__":
    unittest.main()
