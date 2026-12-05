"""Domain enumerations for fixed-income instruments, market conventions, and demand models."""

from enum import Enum


class DayCountConvention(str, Enum):
    """Supported market-standard day-count fraction conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    """Business day adjustment rules for non-business payment/accrual dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class StubConvention(str, Enum):
    """Schedule stub placement rules when tenor is not an exact integer multiple of frequency."""

    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class Frequency(int, Enum):
    """Coupon payment frequency per annum."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class Compounding(str, Enum):
    """Yield compounding conventions."""

    PERIODIC = "PERIODIC"
    CONTINUOUS = "CONTINUOUS"
    SIMPLE = "SIMPLE"


class BondType(str, Enum):
    """Supported fixed-income instrument structures."""

    FIXED_BULLET = "FIXED_BULLET"
    ZERO_COUPON = "ZERO_COUPON"
    AMORTIZING = "AMORTIZING"
    STEP_UP = "STEP_UP"
    FLOATING_RATE = "FLOATING_RATE"
    CALLABLE = "CALLABLE"
    PUTTABLE = "PUTTABLE"


class AmortizationType(str, Enum):
    """Principal repayment schedules for amortizing structures."""

    NONE = "NONE"
    LINEAR = "LINEAR"
    ANNUITY = "ANNUITY"
    CUSTOM = "CUSTOM"


class ElasticityModelType(str, Enum):
    """Demand-curve functional forms for primary/secondary bond issuance pricing."""

    LOG_LINEAR = "LOG_LINEAR"
    LOGISTIC = "LOGISTIC"
    ORDER_BOOK = "ORDER_BOOK"
