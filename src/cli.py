"""One-command end-to-end evaluation CLI for the Yubi High-Precision Bond Pricing Engine."""

from __future__ import annotations

import argparse
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.benchmark import run_benchmarks
from src.domain.enums import (
    AmortizationType,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    ElasticityModelType,
    Frequency,
    StubConvention,
)
from src.domain.models import (
    BenchmarkInstrument,
    CallPutScheduleEntry,
    ElasticityDemandSpec,
    StepUpCoupon,
    TermSheet,
)
from src.engine.elasticity import analyze_price_elasticity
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


def build_sample_market(settlement_date: date) -> tuple[YieldCurve, list[BenchmarkInstrument]]:
    """Construct representative Indian sovereign & corporate benchmark par curve."""
    quotes = [
        BenchmarkInstrument(tenor_years=0.25, par_rate=0.0635, instrument_type="DEPOSIT"),
        BenchmarkInstrument(tenor_years=0.50, par_rate=0.0648, instrument_type="DEPOSIT"),
        BenchmarkInstrument(tenor_years=1.0, par_rate=0.0665, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=2.0, par_rate=0.0682, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=3.0, par_rate=0.0695, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=5.0, par_rate=0.0714, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=7.0, par_rate=0.0728, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=10.0, par_rate=0.0739, frequency=2, instrument_type="PAR_BOND"),
        BenchmarkInstrument(tenor_years=15.0, par_rate=0.0748, frequency=2, instrument_type="PAR_BOND"),
    ]
    curve = YieldCurve.bootstrap(settlement_date, quotes, interpolation="LOG_LINEAR")
    return curve, quotes


def build_sample_instruments() -> list[TermSheet]:
    """Six representative production-grade fixed-income term sheets."""
    return [
        TermSheet(
            bond_id="IN-GSEC-2034",
            isin="IN0020240019",
            currency="INR",
            bond_type=BondType.FIXED_BULLET,
            face_value=Decimal("1000.00"),
            issue_date=date(2024, 6, 15),
            maturity_date=date(2034, 6, 15),
            coupon_rate=Decimal("0.0726"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            calendar="IN_MUMBAI",
        ),
        TermSheet(
            bond_id="CORP-AMORT-2030",
            isin="INE001A07991",
            currency="INR",
            bond_type=BondType.AMORTIZING,
            amortization_type=AmortizationType.LINEAR,
            face_value=Decimal("100000.00"),
            issue_date=date(2025, 4, 10),
            maturity_date=date(2030, 6, 30),
            coupon_rate=Decimal("0.0865"),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_365F,
            stub_convention=StubConvention.SHORT_FRONT,
            calendar="IN_MUMBAI",
        ),
        TermSheet(
            bond_id="NBFC-STEP-CALL-2031",
            isin="INE002B08114",
            currency="INR",
            bond_type=BondType.CALLABLE,
            face_value=Decimal("10000.00"),
            issue_date=date(2025, 1, 15),
            maturity_date=date(2031, 1, 15),
            coupon_rate=Decimal("0.0825"),
            step_up_schedule=[
                StepUpCoupon(effective_date=date(2028, 1, 15), rate=Decimal("0.0890")),
            ],
            option_schedule=[
                CallPutScheduleEntry(exercise_date=date(2028, 7, 15), price_pct=Decimal("100.50"), option_type="CALL"),
                CallPutScheduleEntry(exercise_date=date(2029, 7, 15), price_pct=Decimal("100.00"), option_type="CALL"),
            ],
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            calendar="IN_MUMBAI",
        ),
        TermSheet(
            bond_id="INFRA-FRN-2029",
            isin="INE003C09225",
            currency="INR",
            bond_type=BondType.FLOATING_RATE,
            face_value=Decimal("10000.00"),
            issue_date=date(2025, 3, 1),
            maturity_date=date(2029, 3, 1),
            coupon_rate=Decimal("0.0650"),
            floating_spread_bps=Decimal("115.0"),
            floating_floor=Decimal("0.0675"),
            floating_cap=Decimal("0.0975"),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_360,
            calendar="IN_MUMBAI",
        ),
        TermSheet(
            bond_id="ZERO-STRIPS-2032",
            isin="IN002025Z011",
            currency="INR",
            bond_type=BondType.ZERO_COUPON,
            face_value=Decimal("1000.00"),
            issue_date=date(2025, 2, 1),
            maturity_date=date(2032, 2, 1),
            coupon_rate=Decimal("0.0"),
            frequency=Frequency.ZERO,
            day_count=DayCountConvention.ACT_365F,
            calendar="IN_MUMBAI",
        ),
        TermSheet(
            bond_id="EURO-EOM-2028",
            isin="XS2990123456",
            currency="USD",
            bond_type=BondType.FIXED_BULLET,
            face_value=Decimal("1000.00"),
            issue_date=date(2025, 2, 28),
            maturity_date=date(2028, 11, 30),
            coupon_rate=Decimal("0.0585"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_E_360_ISDA,
            stub_convention=StubConvention.LONG_BACK,
            end_of_month=True,
            calendar="US_NYC",
        ),
    ]


def run_evaluation_pipeline() -> dict[str, Any]:
    """Execute end-to-end market calibration, portfolio valuation, elasticity clearing, and benchmarks."""
    settle = date(2026, 6, 15)
    curve, quotes = build_sample_market(settle)
    instruments = build_sample_instruments()

    # Validate NSS smooth curve fit over bootstrapped nodes.
    nodes = curve.nodes()
    _, nss_params = YieldCurve.fit_nss(
        settle,
        [n.tenor_years for n in nodes],
        [n.zero_rate for n in nodes],
    )

    valuations: list[dict[str, Any]] = []
    for sheet in instruments:
        if sheet.option_schedule:
            res = price_callable_lattice(sheet, settle, curve, volatility=0.011, steps=60, oas_bps=85.0)
            risk = compute_risk_metrics(sheet, settle, curve=curve, cash_flows=res.cash_flows)
            oas_check = solve_oas_bps(sheet, settle, curve, res.clean_price_pct, volatility=0.011, steps=60)
            extra = {"oas_bps": round(oas_check, 4), "option_value_pct": round(res.option_value_pct, 4)}
        else:
            z_bps = 95.0 if "CORP" in sheet.bond_id or "INFRA" in sheet.bond_id else 0.0
            res = price_from_curve(sheet, settle, curve, z_spread_bps=z_bps)
            ytm_val = res.ytm if res.ytm is not None else 0.072
            dec_check = price_from_yield(sheet, settle, ytm_val, high_precision_decimal=True)
            ytm_roundtrip = solve_ytm(sheet, settle, dec_check.clean_price_pct)
            z_roundtrip = solve_z_spread_bps(sheet, settle, curve, res.clean_price_pct)
            risk = compute_risk_metrics(sheet, settle, ytm=ytm_val, curve=curve, cash_flows=res.cash_flows)
            extra = {
                "ytm_pct": round(ytm_val * 100.0, 4),
                "ytm_roundtrip_err_bps": round(abs(ytm_val - ytm_roundtrip) * 10000.0, 8),
                "z_spread_roundtrip_bps": round(z_roundtrip, 4),
            }

        valuations.append(
            {
                "bond_id": sheet.bond_id,
                "bond_type": sheet.bond_type.value,
                "day_count": sheet.day_count.value,
                "clean_price_pct": round(res.clean_price_pct, 6),
                "accrued_pct": round(res.accrued_interest_pct, 6),
                "dirty_price_pct": round(res.dirty_price_pct, 6),
                "mod_duration": round(risk.modified_duration, 4),
                "eff_duration": round(risk.effective_duration, 4),
                "convexity": round(risk.convexity, 4),
                "dv01_per_100": round(risk.dv01_per_100, 6),
                "n_cash_flows": len(res.cash_flows),
                **extra,
            }
        )

    # Price Elasticity of Demand issuance clearing on IN-GSEC-2034 & CORP-AMORT-2030.
    gsec = instruments[0]
    elasticity_specs = [
        ElasticityDemandSpec(
            model_type=ElasticityModelType.LOG_LINEAR,
            target_supply_notional=500_000_000.0,
            reference_price_pct=100.0,
            reference_demand_notional=620_000_000.0,
            price_elasticity=-5.2,
            min_price_pct=92.0,
            max_price_pct=108.0,
        ),
        ElasticityDemandSpec(
            model_type=ElasticityModelType.LOGISTIC,
            target_supply_notional=500_000_000.0,
            reference_price_pct=100.0,
            reference_demand_notional=600_000_000.0,
            max_capacity_notional=1_200_000_000.0,
            steepness=0.45,
            min_price_pct=92.0,
            max_price_pct=108.0,
        ),
        ElasticityDemandSpec(
            model_type=ElasticityModelType.ORDER_BOOK,
            target_supply_notional=500_000_000.0,
            reference_price_pct=100.0,
            reference_demand_notional=650_000_000.0,
            order_book_bids=[
                (97.50, 120_000_000.0),
                (98.75, 160_000_000.0),
                (99.50, 190_000_000.0),
                (100.25, 180_000_000.0),
                (101.00, 140_000_000.0),
                (102.00, 90_000_000.0),
            ],
            min_price_pct=96.0,
            max_price_pct=104.0,
        ),
    ]
    elasticity_outputs = []
    for spec in elasticity_specs:
        er = analyze_price_elasticity(gsec, settle, spec, grid_points=17)
        elasticity_outputs.append(
            {
                "model": er.model_type.value,
                "clearing_price_pct": round(er.clearing_price_pct, 4),
                "clearing_ytm_pct": round(er.clearing_ytm * 100.0, 4),
                "point_elasticity": round(er.clearing_point_elasticity, 4),
                "yield_semi_elasticity": round(er.clearing_yield_semi_elasticity, 4),
                "subscription_ratio": round(er.clearing_subscription_ratio, 4),
                "clearing_gross_proceeds": round(er.clearing_gross_proceeds, 2),
                "max_proceeds_price_pct": round(er.max_proceeds_price_pct, 4),
            }
        )

    bench = run_benchmarks(n_batch=5000, iterations=20)

    return {
        "settlement_date": settle.isoformat(),
        "bootstrapped_curve_nodes": [
            {"tenor_y": n.tenor_years, "zero_pct": round(n.zero_rate * 100.0, 4), "df": round(n.discount_factor, 8)}
            for n in nodes
        ],
        "nss_fit": {
            "beta0": round(nss_params.beta0, 5),
            "beta1": round(nss_params.beta1, 5),
            "tau1": round(nss_params.tau1, 4),
        },
        "valuations": valuations,
        "elasticity_clearing": elasticity_outputs,
        "benchmarks": bench,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("=" * 88)
    print("YUBI HIGH-PRECISION BOND PRICING & PRICE ELASTICITY ENGINE — EVALUATION REPORT")
    print("=" * 88)
    print(f"Settlement Date: {report['settlement_date']}  |  Bootstrapped Pillars: {len(report['bootstrapped_curve_nodes'])}")
    print("\n[1] Bootstrapped Zero-Coupon Yield Curve:")
    print("  Tenor(Y)   ZeroRate(%)   DiscountFactor")
    for n in report["bootstrapped_curve_nodes"]:
        print(f"  {n['tenor_y']:>6.2f}     {n['zero_pct']:>8.4f}%     {n['df']:>12.8f}")

    print("\n[2] Multi-Convention Bond Valuations & Risk Sensitivities:")
    hdr = f"  {'Bond ID':<22} {'Type':<14} {'DayCount':<13} {'Clean%':>9} {'Accr%':>7} {'Dirty%':>9} {'ModDur':>7} {'Conv':>7} {'DV01':>8}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for v in report["valuations"]:
        print(
            f"  {v['bond_id']:<22} {v['bond_type']:<14} {v['day_count']:<13} "
            f"{v['clean_price_pct']:>9.4f} {v['accrued_pct']:>7.4f} {v['dirty_price_pct']:>9.4f} "
            f"{v['mod_duration']:>7.3f} {v['convexity']:>7.2f} {v['dv01_per_100']:>8.5f}"
        )

    print("\n[3] Price Elasticity of Demand — Primary Issuance Clearing (IN-GSEC-2034, Supply=500M):")
    for e in report["elasticity_clearing"]:
        print(
            f"  {e['model']:<12} ClearP={e['clearing_price_pct']:>7.4f}%  ClearYTM={e['clearing_ytm_pct']:>6.4f}%  "
            f"Eps_P={e['point_elasticity']:>6.3f}  YieldSemiEps={e['yield_semi_elasticity']:>6.2f}  "
            f"Proceeds={e['clearing_gross_proceeds']:>14,.2f}"
        )

    b = report["benchmarks"]
    print("\n[4] Empirical Throughput & Precision Benchmarks:")
    print(f"  Batch Portfolio Size         : {b['environment']['n_batch']:,} heterogeneous bonds (max {b['environment']['max_cash_flows_per_bond']} CFs/bond)")
    print(f"  Scalar Decimal Latency (us)  : p50={b['scalar_decimal_latency_us']['p50']} us | p95={b['scalar_decimal_latency_us']['p95']} us | p99={b['scalar_decimal_latency_us']['p99']} us")
    print(f"  SIMD Batch Pricing (5k bonds): p50={b['batch_simd_valuation']['p50_ms']} ms | p95={b['batch_simd_valuation']['p95_ms']} ms | Throughput={b['batch_simd_valuation']['throughput_bonds_per_sec']:,} bonds/sec")
    print(f"  Curve Bootstrap Latency      : p50={b['curve_bootstrap_ms']['p50']} ms | p95={b['curve_bootstrap_ms']['p95']} ms")
    print(f"  Decimal vs SIMD Max Diff     : {b['decimal_vs_batch_max_diff_pct']:.3e} % of par")
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing & Elasticity Engine")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to export JSON report.")
    parser.add_argument("--serve", action="store_true", help="Launch interactive web dashboard and REST API.")
    parser.add_argument("--host", default="127.0.0.1", help="UI server host.")
    parser.add_argument("--port", type=int, default=8080, help="UI server port.")
    args = parser.parse_args()

    if args.serve:
        import uvicorn
        from src.ui.app import app

        uvicorn.run(app, host=args.host, port=args.port)
        return

    report = run_evaluation_pipeline()
    _print_report(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
