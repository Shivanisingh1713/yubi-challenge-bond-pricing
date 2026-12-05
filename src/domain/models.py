"""Pydantic v2 domain models with strict structural invariant enforcement."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.enums import (
    AmortizationType,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    ElasticityModelType,
    Frequency,
    StubConvention,
)
from src.domain.exceptions import ElasticityModelError, InvalidTermSheetError


class StepUpCoupon(BaseModel):
    """Step-up or step-down coupon rate transition effective on a given date."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    rate: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))


class CallPutScheduleEntry(BaseModel):
    """Embedded call or put exercise schedule item."""

    model_config = ConfigDict(frozen=True)

    exercise_date: date
    price_pct: Decimal = Field(gt=Decimal("0"), le=Decimal("300"))
    option_type: Literal["CALL", "PUT"]


class CustomAmortizationEntry(BaseModel):
    """Custom principal amortization fraction (of initial face value) paid on payment_date."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_fraction: Decimal = Field(gt=Decimal("0"), le=Decimal("1"))


class TermSheet(BaseModel):
    """Canonical fixed-income bond term sheet."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(min_length=1, max_length=64)
    isin: Optional[str] = None
    currency: str = Field(default="INR", min_length=3, max_length=3)
    bond_type: BondType = BondType.FIXED_BULLET
    face_value: Decimal = Field(default=Decimal("1000.00"), gt=Decimal("0"))
    issue_date: date
    maturity_date: date
    dated_date: Optional[date] = None
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None
    coupon_rate: Decimal = Field(default=Decimal("0.0"), ge=Decimal("0"), le=Decimal("1"))
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: str = "IN_MUMBAI"
    stub_convention: StubConvention = StubConvention.SHORT_FRONT
    end_of_month: bool = False
    settlement_days: int = Field(default=1, ge=0, le=10)
    redemption_pct: Decimal = Field(default=Decimal("100.0"), gt=Decimal("0"))
    amortization_type: AmortizationType = AmortizationType.NONE
    amortization_schedule: list[CustomAmortizationEntry] = Field(default_factory=list)
    step_up_schedule: list[StepUpCoupon] = Field(default_factory=list)
    floating_spread_bps: Decimal = Decimal("0.0")
    floating_floor: Optional[Decimal] = None
    floating_cap: Optional[Decimal] = None
    option_schedule: list[CallPutScheduleEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "TermSheet":
        eff_dated = self.dated_date or self.issue_date
        if self.maturity_date <= self.issue_date:
            raise InvalidTermSheetError(
                f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})."
            )
        if eff_dated > self.maturity_date:
            raise InvalidTermSheetError("dated_date cannot be after maturity_date.")
        if self.first_coupon_date is not None:
            if not (eff_dated < self.first_coupon_date <= self.maturity_date):
                raise InvalidTermSheetError(
                    "first_coupon_date must lie strictly after dated_date and <= maturity_date."
                )
        if self.penultimate_coupon_date is not None:
            if not (eff_dated <= self.penultimate_coupon_date < self.maturity_date):
                raise InvalidTermSheetError(
                    "penultimate_coupon_date must lie >= dated_date and strictly before maturity_date."
                )
        if self.bond_type == BondType.ZERO_COUPON and self.coupon_rate != Decimal("0"):
            raise InvalidTermSheetError("ZERO_COUPON bonds must have coupon_rate == 0.")
        if self.bond_type != BondType.ZERO_COUPON and self.frequency == Frequency.ZERO:
            raise InvalidTermSheetError("Only ZERO_COUPON bonds may specify Frequency.ZERO.")
        if (
            self.floating_floor is not None
            and self.floating_cap is not None
            and self.floating_floor > self.floating_cap
        ):
            raise InvalidTermSheetError("floating_floor cannot exceed floating_cap.")
        if self.amortization_type == AmortizationType.CUSTOM:
            total_frac = sum((e.principal_fraction for e in self.amortization_schedule), Decimal("0"))
            if total_frac > Decimal("1.0000001"):
                raise InvalidTermSheetError(
                    f"Custom amortization fractions sum to {total_frac} > 1.0."
                )
        for opt in self.option_schedule:
            if not (self.issue_date < opt.exercise_date <= self.maturity_date):
                raise InvalidTermSheetError(
                    f"Option exercise date {opt.exercise_date} outside (issue_date, maturity_date]."
                )
        return self


class CashFlow(BaseModel):
    """Single scheduled cash-flow event with accrual and principal accounting."""

    model_config = ConfigDict(frozen=True)

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    day_count_fraction: Decimal
    coupon_rate: Decimal
    notional_start: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_stub: bool = False


class BenchmarkInstrument(BaseModel):
    """Market quote used for deterministic yield-curve bootstrapping."""

    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(gt=0.0, le=100.0)
    par_rate: float = Field(ge=-0.10, le=1.0)
    frequency: int = Field(default=2, ge=1, le=12)
    instrument_type: Literal["DEPOSIT", "PAR_BOND"] = "PAR_BOND"


class YieldCurvePoint(BaseModel):
    """Calibrated zero-rate and discount factor node on the bootstrapped curve."""

    model_config = ConfigDict(frozen=True)

    tenor_years: float
    zero_rate: float
    discount_factor: float


class RiskMetrics(BaseModel):
    """First- and second-order interest rate sensitivity metrics."""

    model_config = ConfigDict(frozen=True)

    macaulay_duration: float
    modified_duration: float
    effective_duration: float
    convexity: float
    dv01_per_100: float
    dv01_position: float
    key_rate_durations: dict[str, float] = Field(default_factory=dict)


class PricingResult(BaseModel):
    """Complete valuation and risk output for a single bond."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    settlement_date: date
    dirty_price_pct: float
    clean_price_pct: float
    accrued_interest_pct: float
    dirty_value: float
    clean_value: float
    accrued_value: float
    ytm: Optional[float] = None
    z_spread_bps: Optional[float] = None
    oas_bps: Optional[float] = None
    option_value_pct: float = 0.0
    decimal_clean_price_pct: Optional[str] = None
    risk: Optional[RiskMetrics] = None
    cash_flows: list[CashFlow] = Field(default_factory=list)


class ElasticityDemandSpec(BaseModel):
    """Specification of investor demand curve and issuance supply target."""

    model_config = ConfigDict(frozen=True)

    model_type: ElasticityModelType = ElasticityModelType.LOG_LINEAR
    target_supply_notional: float = Field(gt=0.0)
    reference_price_pct: float = Field(default=100.0, gt=0.0)
    reference_demand_notional: float = Field(gt=0.0)
    price_elasticity: float = Field(default=-4.5)
    max_capacity_notional: Optional[float] = None
    steepness: float = Field(default=0.35, gt=0.0)
    order_book_bids: list[tuple[float, float]] = Field(default_factory=list)
    min_price_pct: float = Field(default=70.0, gt=0.0)
    max_price_pct: float = Field(default=130.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_demand(self) -> "ElasticityDemandSpec":
        if self.price_elasticity > 0.0:
            raise ElasticityModelError(
                f"price_elasticity ({self.price_elasticity}) must be <= 0 (law of demand)."
            )
        if self.min_price_pct >= self.max_price_pct:
            raise ElasticityModelError("min_price_pct must be strictly less than max_price_pct.")
        if self.model_type == ElasticityModelType.ORDER_BOOK and not self.order_book_bids:
            raise ElasticityModelError("ORDER_BOOK model requires non-empty order_book_bids.")
        return self


class ElasticityPoint(BaseModel):
    """Single point on the price-demand-yield frontier."""

    model_config = ConfigDict(frozen=True)

    price_pct: float
    ytm: float
    demand_notional: float
    gross_proceeds: float
    point_price_elasticity: float
    yield_semi_elasticity: float
    subscription_ratio: float


class ElasticityResult(BaseModel):
    """Optimal clearing price, yield, and revenue/cost frontier under price elasticity."""

    model_config = ConfigDict(frozen=True)

    model_type: ElasticityModelType
    clearing_price_pct: float
    clearing_ytm: float
    clearing_demand_notional: float
    clearing_subscription_ratio: float
    clearing_point_elasticity: float
    clearing_yield_semi_elasticity: float
    max_proceeds_price_pct: float
    max_proceeds_ytm: float
    max_gross_proceeds: float
    clearing_gross_proceeds: float
    is_feasible: bool
    frontier: list[ElasticityPoint] = Field(default_factory=list)
