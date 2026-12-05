"""Deterministic yield-curve bootstrapper, interpolator, and Nelson-Siegel-Svensson model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares

from src.domain.exceptions import CurveCalibrationError
from src.domain.models import BenchmarkInstrument, YieldCurvePoint


@dataclass(frozen=True)
class NSSParams:
    """Nelson-Siegel-Svensson parametric zero-rate curve parameters."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def zero_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate continuous zero rate r(t) for tenor t > 0."""
        t_arr = np.asarray(t, dtype=np.float64)
        t_safe = np.maximum(t_arr, 1e-8)
        x1 = t_safe / self.tau1
        x2 = t_safe / self.tau2
        f1 = (1.0 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = ((1.0 - np.exp(-x2)) / x2) - np.exp(-x2)
        res = self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3
        return float(res) if np.ndim(t) == 0 else res


class YieldCurve:
    """Zero-coupon discount curve supporting bootstrapping, interpolation, and shifts."""

    def __init__(
        self,
        reference_date: date,
        tenors: Sequence[float],
        discount_factors: Sequence[float],
        interpolation: Literal["LOG_LINEAR", "MONOTONE_CUBIC"] = "LOG_LINEAR",
        spread_bps: float = 0.0,
    ) -> None:
        if len(tenors) == 0 or len(tenors) != len(discount_factors):
            raise CurveCalibrationError("Tenors and discount_factors must be non-empty and equal length.")
        t_arr = np.asarray(tenors, dtype=np.float64)
        df_arr = np.asarray(discount_factors, dtype=np.float64)
        if np.any(np.diff(t_arr) <= 0):
            raise CurveCalibrationError("Curve tenors must be strictly increasing.")
        if np.any(df_arr <= 0.0):
            raise CurveCalibrationError("Discount factors must be strictly positive.")

        if t_arr[0] > 0.0:
            t_arr = np.insert(t_arr, 0, 0.0)
            df_arr = np.insert(df_arr, 0, 1.0)

        self.reference_date = reference_date
        self.tenors = t_arr
        self.discount_factors = df_arr
        self.log_dfs = np.log(df_arr)
        self.interpolation = interpolation
        self.spread_bps = float(spread_bps)
        self._pchip = (
            PchipInterpolator(self.tenors, self.log_dfs, extrapolate=True)
            if interpolation == "MONOTONE_CUBIC" and len(self.tenors) >= 2
            else None
        )

    def discount_factor(self, t: float | np.ndarray) -> float | np.ndarray:
        """Compute discount factor DF(t) with continuous spread overlay if present."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = np.ndim(t) == 0
        t_safe = np.maximum(t_arr, 0.0)

        if self._pchip is not None:
            log_df = self._pchip(t_safe)
            # Linear flat-forward extrapolation past final pillar.
            above = t_safe > self.tenors[-1]
            if np.any(above):
                last_slope = (self.log_dfs[-1] - self.log_dfs[-2]) / (self.tenors[-1] - self.tenors[-2])
                log_df = np.where(above, self.log_dfs[-1] + last_slope * (t_safe - self.tenors[-1]), log_df)
        else:
            log_df = np.interp(t_safe, self.tenors, self.log_dfs)
            above = t_safe > self.tenors[-1]
            if np.any(above) and len(self.tenors) >= 2:
                last_slope = (self.log_dfs[-1] - self.log_dfs[-2]) / (self.tenors[-1] - self.tenors[-2])
                log_df = np.where(above, self.log_dfs[-1] + last_slope * (t_safe - self.tenors[-1]), log_df)

        if self.spread_bps != 0.0:
            log_df = log_df - (self.spread_bps / 10000.0) * t_safe

        df = np.exp(log_df)
        df = np.where(t_safe <= 0.0, 1.0, df)
        return float(df) if scalar else df

    def zero_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        """Continuous-compounded zero rate r(t) = -ln(DF(t)) / t."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = np.ndim(t) == 0
        df = self.discount_factor(np.maximum(t_arr, 1e-8))
        r = -np.log(df) / np.maximum(t_arr, 1e-8)
        return float(r) if scalar else r

    def forward_rate(self, t1: float, t2: float) -> float:
        """Simply-compounded forward rate between year fractions t1 < t2."""
        if t2 <= t1:
            raise CurveCalibrationError(f"Forward end t2={t2} must exceed t1={t1}.")
        df1 = float(self.discount_factor(t1))
        df2 = float(self.discount_factor(t2))
        return ((df1 / df2) - 1.0) / (t2 - t1)

    def parallel_shift(self, bps: float) -> "YieldCurve":
        """Return a new YieldCurve shifted in parallel by bps (continuous zero-rate shift)."""
        return YieldCurve(
            reference_date=self.reference_date,
            tenors=self.tenors,
            discount_factors=self.discount_factors,
            interpolation=self.interpolation,
            spread_bps=self.spread_bps + bps,
        )

    def key_rate_shift(self, pillar: float, bps: float, width_years: float = 2.0) -> "YieldCurve":
        """Return a curve with a localized triangular tent bump centered at pillar."""
        shift_dec = bps / 10000.0
        new_dfs = []
        for t, df in zip(self.tenors, self.discount_factors):
            if t <= 0.0:
                new_dfs.append(1.0)
                continue
            dist = abs(t - pillar)
            weight = max(0.0, 1.0 - dist / width_years)
            zero_r = (-np.log(df) / t) + weight * shift_dec
            new_dfs.append(float(np.exp(-zero_r * t)))
        return YieldCurve(
            reference_date=self.reference_date,
            tenors=self.tenors,
            discount_factors=new_dfs,
            interpolation=self.interpolation,
            spread_bps=self.spread_bps,
        )

    def nodes(self) -> list[YieldCurvePoint]:
        """Return calibrated curve pillars excluding t=0."""
        pts: list[YieldCurvePoint] = []
        for t in self.tenors:
            if t <= 0.0:
                continue
            pts.append(
                YieldCurvePoint(
                    tenor_years=float(t),
                    zero_rate=float(self.zero_rate(t)),
                    discount_factor=float(self.discount_factor(t)),
                )
            )
        return pts

    @classmethod
    def from_zero_rates(
        cls,
        reference_date: date,
        tenors: Sequence[float],
        zero_rates: Sequence[float],
        interpolation: Literal["LOG_LINEAR", "MONOTONE_CUBIC"] = "LOG_LINEAR",
    ) -> "YieldCurve":
        """Construct YieldCurve from continuous zero rates."""
        dfs = [float(np.exp(-r * t)) for t, r in zip(tenors, zero_rates)]
        return cls(
            reference_date=reference_date,
            tenors=tenors,
            discount_factors=dfs,
            interpolation=interpolation,
        )

    @classmethod
    def bootstrap(
        cls,
        reference_date: date,
        instruments: Sequence[BenchmarkInstrument],
        interpolation: Literal["LOG_LINEAR", "MONOTONE_CUBIC"] = "LOG_LINEAR",
    ) -> "YieldCurve":
        """Sequentially bootstrap zero-coupon discount factors to reprice all instruments at par."""
        if not instruments:
            raise CurveCalibrationError("At least one benchmark instrument is required.")
        sorted_inst = sorted(instruments, key=lambda x: x.tenor_years)
        solved_t: list[float] = [0.0]
        solved_df: list[float] = [1.0]

        for inst in sorted_inst:
            T = inst.tenor_years
            if T <= solved_t[-1]:
                raise CurveCalibrationError(f"Duplicate or non-increasing benchmark tenor {T}.")

            if inst.instrument_type == "DEPOSIT":
                df_T = 1.0 / (1.0 + inst.par_rate * T)
                if df_T <= 0.0:
                    raise CurveCalibrationError(f"Non-positive deposit DF at tenor {T}.")
                solved_t.append(T)
                solved_df.append(df_T)
                continue

            # PAR_BOND: solve DF(T) so coupon stream + final redemption equals 1.0.
            freq = inst.frequency
            dt = 1.0 / freq
            pay_times: list[float] = []
            curr = T
            while curr > 1e-9:
                pay_times.append(curr)
                curr -= dt
            pay_times.reverse()
            if len(pay_times) > 1 and pay_times[0] < 1e-6:
                pay_times.pop(0)

            coupon_cf = inst.par_rate * dt

            def par_residual(df_candidate: float) -> float:
                trial_curve = cls(
                    reference_date=reference_date,
                    tenors=solved_t + [T],
                    discount_factors=solved_df + [df_candidate],
                    interpolation="LOG_LINEAR",
                )
                pv = sum(coupon_cf * float(trial_curve.discount_factor(t)) for t in pay_times[:-1])
                pv += (1.0 + coupon_cf) * df_candidate
                return pv - 1.0

            try:
                df_T = brentq(par_residual, 1e-6, 2.0, xtol=1e-13, rtol=1e-13)
            except ValueError as exc:
                raise CurveCalibrationError(
                    f"Failed to bracket DF for par bond at tenor={T}, rate={inst.par_rate}."
                ) from exc

            solved_t.append(T)
            solved_df.append(float(df_T))

        return cls(
            reference_date=reference_date,
            tenors=solved_t,
            discount_factors=solved_df,
            interpolation=interpolation,
        )

    @classmethod
    def fit_nss(
        cls,
        reference_date: date,
        tenors: Sequence[float],
        observed_zero_rates: Sequence[float],
        grid_tenors: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0),
    ) -> tuple["YieldCurve", NSSParams]:
        """Calibrate a smooth Nelson-Siegel-Svensson curve via bounded nonlinear least squares."""
        t_obs = np.asarray(tenors, dtype=np.float64)
        r_obs = np.asarray(observed_zero_rates, dtype=np.float64)
        if len(t_obs) < 4 or len(t_obs) != len(r_obs):
            raise CurveCalibrationError("NSS fitting requires at least 4 matching tenor/rate observations.")

        x0 = np.array([float(r_obs[-1]), float(r_obs[0] - r_obs[-1]), 0.0, 0.0, 1.5, 5.0])
        bounds = (
            np.array([-0.05, -0.30, -0.30, -0.30, 0.05, 0.25]),
            np.array([0.40, 0.30, 0.30, 0.30, 20.0, 40.0]),
        )

        def residuals(x: np.ndarray) -> np.ndarray:
            params = NSSParams(*x.tolist())
            return params.zero_rate(t_obs) - r_obs

        sol = least_squares(residuals, x0=x0, bounds=bounds, xtol=1e-12, ftol=1e-12)
        params = NSSParams(*sol.x.tolist())
        fitted_rates = params.zero_rate(np.asarray(grid_tenors, dtype=np.float64))
        curve = cls.from_zero_rates(reference_date, grid_tenors, fitted_rates.tolist(), interpolation="MONOTONE_CUBIC")
        return curve, params
