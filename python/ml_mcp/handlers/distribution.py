"""
Distribution shape analysis.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from ..registry import DataFrameRegistry


def _get_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) < 8:
        raise ValueError("series must contain at least 8 non-null numeric values")
    return s


def _fit_dist(name: str, dist, x: np.ndarray) -> Dict[str, Any]:
    params = dist.fit(x)
    logpdf = dist.logpdf(x, *params)
    loglik = float(np.sum(logpdf))
    k = len(params)
    aic = float(2 * k - 2 * loglik)
    ks_stat, _ = stats.kstest(x, dist.cdf, args=params)
    return {
        "name": name,
        "params": {f"p{i}": float(p) for i, p in enumerate(params)},
        "aic": aic,
        "ks_statistic": float(ks_stat),
    }


def analyze_distribution(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    dataframe_name = str(params["dataframe_name"])
    column = str(params["column"])
    fit_distributions = bool(params.get("fit_distributions", True))
    tail_percentiles = params.get("tail_percentiles", [1, 5, 95, 99])

    if not isinstance(tail_percentiles, list) or len(tail_percentiles) == 0:
        raise ValueError("tail_percentiles must be a non-empty array")

    df = registry.get(dataframe_name)
    s = _get_series(df, column)
    x = s.to_numpy(dtype=float)

    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    skewness = float(stats.skew(x, bias=False))
    excess_kurtosis = float(stats.kurtosis(x, bias=False, fisher=True))

    jb_stat, jb_p = stats.jarque_bera(x)
    sh_stat, sh_p = stats.shapiro(x[: min(len(x), 5000)])

    percentiles: Dict[str, float] = {}
    for p in tail_percentiles:
        pf = float(p)
        if pf <= 0 or pf >= 100:
            raise ValueError("tail_percentiles entries must be in (0, 100)")
        percentiles[str(int(pf) if pf.is_integer() else pf)] = float(np.percentile(x, pf))

    if std == 0:
        left_tail_ratio = float("nan")
        right_tail_ratio = float("nan")
    else:
        z_left = (percentiles.get("1") if "1" in percentiles else np.percentile(x, 1)) / std
        z_right = (percentiles.get("99") if "99" in percentiles else np.percentile(x, 99)) / std
        left_tail_ratio = float(abs(z_left) / abs(stats.norm.ppf(0.01)))
        right_tail_ratio = float(abs(z_right) / abs(stats.norm.ppf(0.99)))

    fits: List[Dict[str, Any]] = []
    if fit_distributions:
        fits.append(_fit_dist("normal", stats.norm, x))
        fits.append(_fit_dist("t", stats.t, x))
        fits.append(_fit_dist("skewnorm", stats.skewnorm, x))
        fits = sorted(fits, key=lambda d: float(d["aic"]))

    parts: List[str] = []
    if skewness < -0.2:
        parts.append("Distribution is left-skewed (more extreme negative outcomes).")
    elif skewness > 0.2:
        parts.append("Distribution is right-skewed (more extreme positive outcomes).")
    else:
        parts.append("Distribution is approximately symmetric.")

    if excess_kurtosis > 1.0:
        parts.append("Fat tails detected (excess kurtosis > 1), implying higher tail risk than normal.")
    elif excess_kurtosis < -0.5:
        parts.append("Thin tails detected (negative excess kurtosis).")
    else:
        parts.append("Tail heaviness is near normal.")

    parts.append(
        f"Jarque-Bera p={float(jb_p):.4g} and Shapiro-Wilk p={float(sh_p):.4g} (lower implies less normal-like)."
    )
    if fits:
        parts.append(f"Best fit by AIC: {fits[0]['name']}.")

    return {
        "moments": {
            "mean": mean,
            "std": std,
            "skewness": skewness,
            "excess_kurtosis": excess_kurtosis,
        },
        "normality_tests": {
            "jarque_bera": {"statistic": float(jb_stat), "pvalue": float(jb_p), "is_normal": bool(jb_p > 0.05)},
            "shapiro_wilk": {"statistic": float(sh_stat), "pvalue": float(sh_p)},
        },
        "tail_analysis": {
            "left_tail_ratio": left_tail_ratio,
            "right_tail_ratio": right_tail_ratio,
            "percentiles": percentiles,
        },
        "distribution_fits": fits,
        "interpretation": " ".join(parts),
    }

