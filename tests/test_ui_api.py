"""Integration tests for the Starlette REST API and interactive dashboard."""

import unittest

from starlette.testclient import TestClient

from src.ui.app import app


class TestUiAndApi(unittest.TestCase):
    """Verify UI HTML serving and JSON pricing/elasticity endpoints."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_and_dashboard_html(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_ui = self.client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("Yubi High-Precision Bond Pricing", r_ui.text)

    def test_price_and_elasticity_endpoints(self) -> None:
        payload = {
            "coupon_rate": 0.075,
            "ytm": 0.0725,
            "maturity_date": "2034-06-15",
            "day_count": "ACT/ACT_ICMA",
            "frequency": 2,
            "amortization_type": "NONE",
            "price_elasticity": -4.8,
            "supply_millions": 500,
        }
        r_price = self.client.post("/api/price", json=payload)
        self.assertEqual(r_price.status_code, 200)
        data_p = r_price.json()
        self.assertGreater(data_p["clean_price_pct"], 100.0)
        self.assertIn("risk", data_p)

        r_el = self.client.post("/api/elasticity", json=payload)
        self.assertEqual(r_el.status_code, 200)
        data_e = r_el.json()
        self.assertTrue(data_e["is_feasible"])
        self.assertGreater(len(data_e["frontier"]), 10)


if __name__ == "__main__":
    unittest.main()
