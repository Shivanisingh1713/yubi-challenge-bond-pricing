"""Typed domain exceptions for deterministic validation and solver diagnostics."""


class BondPricingError(Exception):
    """Base exception for all pricing engine errors."""


class InvalidTermSheetError(BondPricingError):
    """Raised when an instrument term sheet violates structural or mathematical invariants."""


class CalendarError(BondPricingError):
    """Raised on invalid holiday calendars or date roll bounds."""


class CurveCalibrationError(BondPricingError):
    """Raised when yield-curve bootstrapping fails to bracket or converge."""


class ConvergenceError(BondPricingError):
    """Raised when YTM, Z-spread, or optimal clearing solver fails to converge."""


class ElasticityModelError(BondPricingError):
    """Raised on non-economic demand parameters (e.g., positive price elasticity)."""
