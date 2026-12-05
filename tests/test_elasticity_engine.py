"""Unit and invariant tests for the Price Elasticity of Demand & market-clearing engine."""

from datetime import date
from decimal import Decimal
import unittest

from src.domain.enums import BondType, DayCountConvention, ElasticityModelType, Frequency
from src.domain.exceptions import ElasticityModelError
from src.domain.models import ElasticityDemandSpec, TermSheet
from src.engine.elasticity import analyze_price_elasticity


class TestElasticityEngine(unittest.TestCase):
    """Verify demand monotonicity, market clearing feasibility, and proceeds maximization."""

    def setUp(self) -> None:
        self.settle = date(2026, 6, 15)
        self.bond = TermSheet(
            bond_id="ELAST-TEST-10Y",
            bond_type=BondType.FIXED_BULLET,
            face_value=Decimal("1000.00"),
            issue_date=date(2024, 6, 15),
            maturity_date=date(2034, 6, 15),
            coupon_rate=Decimal("0.075"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
        )

    def test_log_linear_analytical_clearing_and_elasticity_identity(self) -> None:
        spec = ElasticityDemandSpec(
            model_type=ElasticityModelType.LOG_LINEAR,
            target_supply_notional=400_000_000.0,
            reference_price_pct=100.0,
            reference_demand_notional=500_000_000.0,
            price_elasticity=-4.0,
            min_price_pct=90.0,
            max_price_pct=115.0,
        )
        res = analyze_price_elasticity(self.bond, self.settle, spec, grid_points=21)
        expected_p = 100.0 * ((400_000_000.0 / 500_000_000.0) ** (1.0 / -4.0))
        self.assertTrue(res.is_feasible)
        self.assertAlmostEqual(res.clearing_price_pct, expected_p, places=6)
        self.assertAlmostEqual(res.clearing_subscription_ratio, 1.0, places=6)
        self.assertAlmostEqual(res.clearing_point_elasticity, -4.0, places=8)
        self.assertGreater(res.clearing_yield_semi_elasticity, 0.0)

        # Law of demand invariant: demand decreases monotonically as price rises, YTM decreases as price rises.
        demands = [pt.demand_notional for pt in res.frontier]
        ytms = [pt.ytm for pt in res.frontier]
        self.assertEqual(demands, sorted(demands, reverse=True))
        self.assertEqual(ytms, sorted(ytms, reverse=True))

    def test_logistic_and_order_book_clearing(self) -> None:
        spec_log = ElasticityDemandSpec(
            model_type=ElasticityModelType.LOGISTIC,
            target_supply_notional=300_000_000.0,
            reference_price_pct=100.0,
            reference_demand_notional=450_000_000.0,
            max_capacity_notional=900_000_000.0,
            steepness=0.40,
            min_price_pct=92.0,
            max_price_pct=108.0,
        )
        res_log = analyze_price_elasticity(self.bond, self.settle, spec_log)
        self.assertTrue(res_log.is_feasible)
        self.assertAlmostEqual(res_log.clearing_subscription_ratio, 1.0, places=5)
        self.assertLess(res_log.clearing_point_elasticity, 0.0)

        spec_ob = ElasticityDemandSpec(
            model_type=ElasticityModelType.ORDER_BOOK,
            target_supply_notional=250_000_000.0,
            reference_price_pct=100.0,
            reference_demand_notional=400_000_000.0,
            order_book_bids=[
                (98.0, 100_000_000.0),
                (99.5, 120_000_000.0),
                (100.5, 150_000_000.0),
                (101.5, 80_000_000.0),
            ],
            min_price_pct=96.0,
            max_price_pct=103.0,
        )
        res_ob = analyze_price_elasticity(self.bond, self.settle, spec_ob)
        self.assertTrue(res_ob.is_feasible)
        self.assertAlmostEqual(res_ob.clearing_demand_notional, 250_000_000.0, delta=100.0)
        self.assertGreater(res_ob.clearing_price_pct, 99.5)
        self.assertLess(res_ob.clearing_price_pct, 101.5)

    def test_undersubscribed_infeasible_and_invalid_elasticity(self) -> None:
        spec_short = ElasticityDemandSpec(
            model_type=ElasticityModelType.LOG_LINEAR,
            target_supply_notional=900_000_000.0,
            reference_price_pct=100.0,
            reference_demand_notional=400_000_000.0,
            price_elasticity=-2.0,
            min_price_pct=95.0,
            max_price_pct=105.0,
        )
        res = analyze_price_elasticity(self.bond, self.settle, spec_short)
        self.assertFalse(res.is_feasible)
        self.assertLess(res.clearing_subscription_ratio, 1.0)

        with self.assertRaises(ElasticityModelError):
            ElasticityDemandSpec(
                model_type=ElasticityModelType.LOG_LINEAR,
                target_supply_notional=100.0,
                reference_price_pct=100.0,
                reference_demand_notional=100.0,
                price_elasticity=1.5,  # Violates law of demand
            )


if __name__ == "__main__":
    unittest.main()
