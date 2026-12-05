"""High-throughput vectorized NumPy batch pricing engine for large bond portfolios."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from src.calendar.day_count import year_fraction
from src.domain.enums import Compounding, DayCountConvention
from src.domain.models import TermSheet
from src.engine.pricer import compute_accrued_interest
from src.market.yield_curve import YieldCurve
from src.schedule.generator import generate_cash_flows


@dataclass(frozen=True)
class BatchPricingSummary:
    """Vectorized portfolio valuation arrays (all aligned on axis 0 across N bonds)."""

    bond_ids: list[str]
    dirty_prices_pct: np.ndarray
    clean_prices_pct: np.ndarray
    accrued_pct: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01_per_100: np.ndarray


class BatchBondPricer:
    """Packs heterogeneous cash-flow schedules into contiguous padded tensors for SIMD pricing."""

    def __init__(self, sheets: Sequence[TermSheet], settlement_date: date) -> None:
        self.sheets = list(sheets)
        self.settlement_date = settlement_date
        self.n_bonds = len(self.sheets)
        self.bond_ids = [s.bond_id for s in self.sheets]

        schedules = [generate_cash_flows(s) for s in self.sheets]
        future_lists = [
            [cf for cf in cfs if cf.payment_date > settlement_date]
            for cfs in schedules
        ]
        self.max_flows = max((len(fl) for fl in future_lists), default=1)

        self.times = np.zeros((self.n_bonds, self.max_flows), dtype=np.float64)
        self.amounts_pct = np.zeros((self.n_bonds, self.max_flows), dtype=np.float64)
        self.mask = np.zeros((self.n_bonds, self.max_flows), dtype=np.float64)
        self.freqs = np.ones(self.n_bonds, dtype=np.float64)
        self.accrued_pct = np.zeros(self.n_bonds, dtype=np.float64)

        for i, (sheet, cfs, fl) in enumerate(zip(self.sheets, schedules, future_lists)):
            freq_int = max(sheet.frequency.value, 1)
            self.freqs[i] = float(freq_int)
            _, acc_pct = compute_accrued_interest(sheet, cfs, settlement_date)
            self.accrued_pct[i] = float(acc_pct)
            dc_time = (
                sheet.day_count
                if sheet.day_count != DayCountConvention.ACT_ACT_ICMA
                else DayCountConvention.ACT_365F
            )
            face = float(sheet.face_value)
            for j, cf in enumerate(fl):
                self.times[i, j] = year_fraction(settlement_date, cf.payment_date, dc_time, frequency=freq_int)
                self.amounts_pct[i, j] = (float(cf.total_amount) / face) * 100.0
                self.mask[i, j] = 1.0

    def price_by_yields(
        self,
        yields: Sequence[float] | np.ndarray,
        compounding: Compounding = Compounding.PERIODIC,
    ) -> BatchPricingSummary:
        """Vectorized valuation, duration, convexity, and DV01 across N bonds simultaneously."""
        y = np.asarray(yields, dtype=np.float64)
        if y.shape != (self.n_bonds,):
            raise ValueError(f"Expected yields shape ({self.n_bonds},), got {y.shape}.")

        y_col = y[:, None]
        f_col = self.freqs[:, None]

        if compounding == Compounding.CONTINUOUS:
            dfs = np.exp(-y_col * self.times) * self.mask
            pvs = self.amounts_pct * dfs
            dirty = np.sum(pvs, axis=1)
            mod_dur = np.sum(self.times * pvs, axis=1) / np.maximum(dirty, 1e-12)
            conv = np.sum((self.times ** 2) * pvs, axis=1) / np.maximum(dirty, 1e-12)
        else:
            base = 1.0 + y_col / f_col
            dfs = np.power(base, -f_col * self.times) * self.mask
            pvs = self.amounts_pct * dfs
            dirty = np.sum(pvs, axis=1)
            mac_dur = np.sum(self.times * pvs, axis=1) / np.maximum(dirty, 1e-12)
            mod_dur = mac_dur / base[:, 0]
            conv = (
                np.sum(self.times * (self.times + 1.0 / f_col) * pvs, axis=1)
                / np.maximum(dirty * (base[:, 0] ** 2), 1e-12)
            )

        clean = dirty - self.accrued_pct
        dv01 = mod_dur * dirty * 1e-4

        return BatchPricingSummary(
            bond_ids=self.bond_ids,
            dirty_prices_pct=dirty,
            clean_prices_pct=clean,
            accrued_pct=self.accrued_pct.copy(),
            modified_durations=mod_dur,
            convexities=conv,
            dv01_per_100=dv01,
        )

    def price_by_curve(
        self,
        curve: YieldCurve,
        z_spreads_bps: Sequence[float] | np.ndarray | None = None,
    ) -> BatchPricingSummary:
        """Vectorized curve discounting with optional per-bond Z-spread vector."""
        dfs_curve = np.asarray(curve.discount_factor(self.times), dtype=np.float64) * self.mask
        if z_spreads_bps is not None:
            z_col = (np.asarray(z_spreads_bps, dtype=np.float64) / 10000.0)[:, None]
            dfs_curve = dfs_curve * np.exp(-z_col * self.times) * self.mask

        pvs = self.amounts_pct * dfs_curve
        dirty = np.sum(pvs, axis=1)
        clean = dirty - self.accrued_pct
        # Effective zero-curve duration approximation using time-weighted PV.
        eff_dur = np.sum(self.times * pvs, axis=1) / np.maximum(dirty, 1e-12)
        conv = np.sum((self.times ** 2) * pvs, axis=1) / np.maximum(dirty, 1e-12)
        dv01 = eff_dur * dirty * 1e-4

        return BatchPricingSummary(
            bond_ids=self.bond_ids,
            dirty_prices_pct=dirty,
            clean_prices_pct=clean,
            accrued_pct=self.accrued_pct.copy(),
            modified_durations=eff_dur,
            convexities=conv,
            dv01_per_100=dv01,
        )
