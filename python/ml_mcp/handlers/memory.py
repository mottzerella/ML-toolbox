"""
Hurst exponent (memory) analysis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _get_series(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) < 40:
        raise ValueError("series must contain at least 40 non-null numeric values")
    return s.to_numpy(dtype=float)


def _windows(n: int, min_window: int, max_window: int) -> List[int]:
    if min_window < 2:
        raise ValueError("min_window must be >= 2")
    if max_window < min_window:
        raise ValueError("max_window must be >= min_window")
    # Log-spaced windows between min and max with uniqueness.
    ws = np.unique(np.round(np.logspace(np.log10(min_window), np.log10(max_window), num=12)).astype(int))
    ws = ws[(ws >= min_window) & (ws <= max_window)]
    return ws.tolist()


def _hurst_rs(x: np.ndarray, min_window: int, max_window: int) -> float:
    from hurst import compute_Hc

    h, _, _ = compute_Hc(x, kind="change", min_window=min_window, max_window=max_window, simplified=True)
    return float(h)


def _hurst_dma(x: np.ndarray, min_window: int, max_window: int) -> float:
    ws = _windows(len(x), min_window=min_window, max_window=max_window)
    if len(ws) < 2:
        raise ValueError("insufficient window sizes for DMA")

    fluct: List[float] = []
    valid_ws: List[int] = []
    for w in ws:
        if w >= len(x):
            continue
        ma = pd.Series(x).rolling(window=w, center=True, min_periods=w).mean().to_numpy(dtype=float)
        resid = x - ma
        resid = resid[~np.isnan(resid)]
        if len(resid) < w:
            continue
        f = float(np.sqrt(np.mean(resid**2)))
        if np.isfinite(f) and f > 0:
            fluct.append(f)
            valid_ws.append(w)

    if len(valid_ws) < 2:
        raise ValueError("DMA failed to compute enough fluctuation points")

    slope, _ = np.polyfit(np.log(valid_ws), np.log(fluct), 1)
    return float(slope)


def _hurst_dsod(x: np.ndarray, min_window: int, max_window: int) -> float:
    if len(x) < 3:
        raise ValueError("series too short for DSOD")
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    # Apply R/S on the transformed series.
    return _hurst_rs(d2, min_window=min_window, max_window=max_window)


def _block_bootstrap_ci(
    x: np.ndarray, estimator, min_window: int, max_window: int, n_boot: int = 200
) -> Tuple[float, float]:
    n = len(x)
    block = max(5, min_window)
    k = int(np.ceil(n / block))
    hs: List[float] = []
    rng = np.random.default_rng(42)

    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), size=k)
        sample = np.concatenate([x[s : s + block] for s in starts], axis=0)[:n]
        try:
            h = float(estimator(sample, min_window=min_window, max_window=max_window))
        except Exception:
            continue
        if np.isfinite(h):
            hs.append(h)

    if len(hs) < 20:
        return (float("nan"), float("nan"))

    lo, hi = np.percentile(np.array(hs, dtype=float), [2.5, 97.5]).tolist()
    return float(lo), float(hi)


def compute_hurst_exponent(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    dataframe_name = str(params["dataframe_name"])
    column = str(params["column"])
    method = str(params.get("method", "rs")).lower()
    min_window = int(params.get("min_window", 10))
    max_window_in = params.get("max_window")

    df = registry.get(dataframe_name)
    x = _get_series(df, column)

    if max_window_in is None:
        max_window = max(min_window + 1, int(len(x) / 4))
    else:
        max_window = int(max_window_in)

    if method == "rs":
        est = _hurst_rs
    elif method == "dma":
        est = _hurst_dma
    elif method == "dsod":
        est = _hurst_dsod
    else:
        raise ValueError("method must be one of: rs, dma, dsod")

    h = float(est(x, min_window=min_window, max_window=max_window))
    ci_lo, ci_hi = _block_bootstrap_ci(x, est, min_window=min_window, max_window=max_window)

    if h < 0.45:
        regime = "mean_reverting"
        interp = "H < 0.5 suggests anti-persistent dynamics consistent with mean reversion."
    elif h > 0.55:
        regime = "trending"
        interp = "H > 0.5 suggests persistent dynamics consistent with trending / momentum."
    else:
        regime = "random_walk"
        interp = "H near 0.5 suggests behavior consistent with a random walk (weak long-term memory)."

    return {
        "hurst_exponent": float(h),
        "confidence_interval": [float(ci_lo), float(ci_hi)],
        "regime": regime,
        "interpretation": interp,
    }

