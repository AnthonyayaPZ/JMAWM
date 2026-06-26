"""Dose Predictor evaluation: DVH key-point errors + γ-index pass rate (Table B).

These verify that the Dose Predictor's field matches the real RTP dose *under the same
prescription* — i.e. that the spatial action SADA receives is clinically faithful
(`Context/创新点3` §4.2). They do NOT evaluate policy decision consistency.

  - DVH key points: target D95 / V100 / Dmean ; OAR Dmax / V12Gy. D_x(roi,x) = the
    minimum dose received by the hottest x% of the ROI volume (standard RT convention).
  - γ-index (3%/3mm): combined dose + distance agreement; pass rate = fraction of
    voxels with γ ≤ 1. Computed with `pymedphys.gamma` when available, else a built-in
    local-γ fallback (documented as approximate).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def D_x(dose: np.ndarray, roi: np.ndarray, x: float) -> float:
    """Minimum dose to the hottest x% of the ROI (Dx). roi: boolean/0-1 mask."""
    vals = dose[roi > 0]
    if vals.size == 0:
        return 0.0
    vals = np.sort(vals)[::-1]
    i = min(int(len(vals) * x / 100.0), len(vals) - 1)
    return float(vals[i])


def V_x(dose: np.ndarray, roi: np.ndarray, gy: float) -> float:
    """Fraction of ROI volume receiving ≥ gy Gy (V_xGy), in %."""
    vals = dose[roi > 0]
    if vals.size == 0:
        return 0.0
    return float((vals >= gy).mean() * 100.0)


def dvh_errors(dose_pred: np.ndarray, dose_true: np.ndarray,
               gtv: np.ndarray, oar: Optional[np.ndarray] = None,
               rx_dose: float = 20.0) -> Dict[str, float]:
    """Absolute errors of standard DVH key points between predicted and true dose."""
    out = {
        "err_D95": abs(D_x(dose_pred, gtv, 95) - D_x(dose_true, gtv, 95)),
        "err_Dmean_gtv": abs(dose_pred[gtv > 0].mean() - dose_true[gtv > 0].mean())
        if gtv.sum() > 0 else 0.0,
        "err_V100": abs(V_x(dose_pred, gtv, rx_dose) - V_x(dose_true, gtv, rx_dose)),
    }
    if oar is not None and oar.sum() > 0:
        out["err_Dmax_oar"] = abs(dose_pred[oar > 0].max() - dose_true[oar > 0].max())
        out["err_V12_oar"] = abs(V_x(dose_pred, oar, 12.0) - V_x(dose_true, oar, 12.0))
    return {k: float(v) for k, v in out.items()}


def gamma_pass_rate(dose_ref: np.ndarray, dose_eval: np.ndarray,
                    spacing=(1.0, 1.0, 1.0), dose_pct: float = 3.0,
                    dist_mm: float = 3.0, cutoff_pct: float = 10.0) -> float:
    """γ(3%/3mm) pass rate. Uses pymedphys if installed, else a local-γ fallback."""
    dose_ref = np.asarray(dose_ref, np.float64)
    dose_eval = np.asarray(dose_eval, np.float64)
    try:
        import pymedphys
        axes = tuple(np.arange(s) * sp for s, sp in zip(dose_ref.shape, spacing))
        g = pymedphys.gamma(axes, dose_ref, axes, dose_eval,
                            dose_percent_threshold=dose_pct,
                            distance_mm_threshold=dist_mm,
                            lower_percent_dose_cutoff=cutoff_pct, quiet=True)
        valid = ~np.isnan(g)
        return float((g[valid] <= 1).sum() / max(valid.sum(), 1))
    except Exception:
        return _local_gamma_fallback(dose_ref, dose_eval, spacing, dose_pct, dist_mm, cutoff_pct)


def _local_gamma_fallback(dose_ref, dose_eval, spacing, dose_pct, dist_mm, cutoff_pct) -> float:
    """Approximate local γ over a ±1-voxel search window (no SciPy dependency)."""
    dmax = dose_ref.max()
    if dmax <= 0:
        return 1.0
    dd = dose_pct / 100.0 * dmax
    cutoff = cutoff_pct / 100.0 * dmax
    sx, sy, sz = spacing
    region = dose_ref >= cutoff
    best = np.full(dose_ref.shape, np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                shifted = np.roll(dose_eval, (di, dj, dk), axis=(0, 1, 2))
                dist2 = (di * sx) ** 2 + (dj * sy) ** 2 + (dk * sz) ** 2
                g2 = ((dose_ref - shifted) ** 2) / (dd ** 2) + dist2 / (dist_mm ** 2)
                best = np.minimum(best, g2)
    gamma = np.sqrt(best)
    return float((gamma[region] <= 1).sum() / max(region.sum(), 1))


def evaluate_dose(dose_pred: np.ndarray, dose_true: np.ndarray, gtv: np.ndarray,
                  oar: Optional[np.ndarray] = None, rx_dose: float = 20.0,
                  spacing=(1.0, 1.0, 1.0)) -> Dict[str, float]:
    """One-call summary: DVH key-point errors + γ pass rate."""
    out = dvh_errors(dose_pred, dose_true, gtv, oar, rx_dose)
    out["gamma_pass_rate_3_3"] = gamma_pass_rate(dose_true, dose_pred, spacing)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    gtv = (rng.random((24, 24, 24)) > 0.8).astype(np.float32)
    true = gtv * 20.0 + rng.normal(0, 0.5, gtv.shape)
    pred = true + rng.normal(0, 0.8, gtv.shape)
    print("dose eval smoke:", evaluate_dose(pred, true, gtv, rx_dose=20.0))
