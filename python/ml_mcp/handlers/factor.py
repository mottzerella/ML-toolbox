"""
Cross-sectional and factor analysis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats as st

from ..registry import DataFrameRegistry


def _get_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")
    s = pd.to_numeric(df[column], errors="coerce")
    return s


def _select_factor_columns(factors: pd.DataFrame, model: str, factor_columns: Optional[List[str]]) -> List[str]:
    if factor_columns is not None:
        cols = [str(c) for c in factor_columns]
        missing = [c for c in cols if c not in factors.columns]
        if missing:
            raise KeyError(f"Factor columns not found: {missing}")
        return cols

    # Heuristic selection from available columns.
    want_map = {
        "capm": ["MKT", "MKT_RF", "market", "mkt"],
        "ff3": ["MKT", "MKT_RF", "SMB", "HML"],
        "ff5": ["MKT", "MKT_RF", "SMB", "HML", "RMW", "CMA"],
    }
    want = want_map.get(model, [])
    cols: List[str] = []
    for w in want:
        for c in factors.columns.astype(str):
            if c.upper() == w or c.lower() == w.lower():
                if c not in cols:
                    cols.append(c)
    if cols:
        # Drop RF if present; callers can include it explicitly in factor_columns for excess return regressions.
        cols = [c for c in cols if c.upper() != "RF"]
    if model in {"capm", "ff3", "ff5"} and len(cols) == 0:
        raise ValueError("factor_columns is required when standard factor names are not present in factors_dataframe")
    return cols


def compute_factor_exposures(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import statsmodels.api as sm

    dataframe_name = str(params["dataframe_name"])
    returns_column = str(params["returns_column"])
    factors_dataframe = params.get("factors_dataframe")
    factor_columns = params.get("factor_columns")
    model = str(params.get("model", "ff3")).lower()
    rolling_window = params.get("rolling_window")

    if factors_dataframe is None:
        raise ValueError("factors_dataframe is required (built-in factor download is not implemented)")

    df = registry.get(dataframe_name)
    fac_df = registry.get(str(factors_dataframe))

    y = _get_series(df, returns_column)
    fac_cols = _select_factor_columns(
        fac_df,
        model=model,
        factor_columns=[str(c) for c in factor_columns] if isinstance(factor_columns, list) else None,
    )

    X = fac_df[fac_cols].apply(pd.to_numeric, errors="coerce")
    aligned = pd.concat([y, X], axis=1, join="inner").dropna()
    if len(aligned) < 60:
        raise ValueError("need at least 60 aligned observations between returns and factors")

    y_al = aligned.iloc[:, 0]
    X_al = sm.add_constant(aligned.iloc[:, 1:], has_constant="add")

    res = sm.OLS(y_al, X_al).fit()

    betas = {k: float(v) for k, v in res.params.items() if k != "const"}
    alpha = float(res.params.get("const", np.nan))
    alpha_p = float(res.pvalues.get("const", np.nan))
    alpha_ann = alpha * 252.0

    contrib = {k: float(aligned[k].mean() * betas.get(k, 0.0)) for k in betas.keys()}
    resid_vol = float(np.std(res.resid, ddof=1) * np.sqrt(252.0))

    rolling_exposures: Optional[Dict[str, Any]] = None
    if rolling_window is not None:
        w = int(rolling_window)
        if w < 20:
            raise ValueError("rolling_window must be >= 20")
        betas_ts: Dict[str, List[float]] = {k: [] for k in betas.keys()}
        alpha_ts: List[float] = []
        dates: List[str] = []
        for end in range(w, len(aligned) + 1):
            sub = aligned.iloc[end - w : end]
            y_s = sub.iloc[:, 0]
            X_s = sm.add_constant(sub.iloc[:, 1:], has_constant="add")
            r = sm.OLS(y_s, X_s).fit()
            alpha_ts.append(float(r.params.get("const", np.nan)))
            for k in betas.keys():
                betas_ts[k].append(float(r.params.get(k, np.nan)))
            dates.append(str(sub.index[-1]))
        rolling_exposures = {"dates": dates, "alpha": alpha_ts, "betas": betas_ts}

    interp = []
    interp.append(f"R²={float(res.rsquared):.3f}.")
    top_beta = sorted(betas.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    if top_beta:
        interp.append("Largest exposures: " + ", ".join(f"{k}={v:.3g}" for k, v in top_beta) + ".")
    if alpha_p < 0.05:
        interp.append("Alpha is statistically significant at 5% level (in-sample).")
    else:
        interp.append("Alpha is not statistically significant at 5% level (in-sample).")

    return {
        "factor_loadings": betas,
        "alpha": {
            "value": alpha,
            "annualized": alpha_ann,
            "pvalue": alpha_p,
            "significant": bool(alpha_p < 0.05) if np.isfinite(alpha_p) else False,
        },
        "r_squared": float(res.rsquared),
        "factor_contributions": contrib,
        "residual_volatility": resid_vol,
        "rolling_exposures": rolling_exposures,
        "interpretation": " ".join(interp),
    }


def analyze_factor_performance(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from alphalens import performance as perf
    from alphalens.utils import get_clean_factor_and_forward_returns

    factor_dataframe = str(params["factor_dataframe"])
    prices_dataframe = str(params["prices_dataframe"])
    factor_column = str(params["factor_column"])
    quantiles = int(params.get("quantiles", 5))
    periods = params.get("periods", [1, 5, 21])
    groupby_column = params.get("groupby_column")

    if quantiles < 2:
        raise ValueError("quantiles must be >= 2")
    if not isinstance(periods, list) or len(periods) == 0:
        raise ValueError("periods must be a non-empty array")

    fdf = registry.get(factor_dataframe)
    pdf = registry.get(prices_dataframe)

    if factor_column not in fdf.columns:
        raise KeyError(f"Column not found in factor_dataframe: {factor_column}")
    if not isinstance(fdf.index, pd.MultiIndex) or fdf.index.nlevels < 2:
        raise ValueError("factor_dataframe must be MultiIndex with levels (date, asset)")

    factor = pd.to_numeric(fdf[factor_column], errors="coerce")
    factor.index = fdf.index

    groupby = None
    if groupby_column is not None:
        gc = str(groupby_column)
        if gc not in fdf.columns:
            raise KeyError(f"Column not found in factor_dataframe: {gc}")
        groupby = fdf[gc]
        groupby.index = fdf.index

    prices = pdf.apply(pd.to_numeric, errors="coerce")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices_dataframe must be indexed by a DatetimeIndex")

    factor_data = get_clean_factor_and_forward_returns(
        factor=factor,
        prices=prices,
        groupby=groupby,
        quantiles=quantiles,
        periods=[int(p) for p in periods],
        filter_zscore=None,
        max_loss=0.35,
        cumulative_returns=True,
    )

    ic = perf.factor_information_coefficient(factor_data, group_adjust=False, by_group=False)
    ic_vals = ic.to_numpy(dtype=float).reshape(-1)
    ic_vals = ic_vals[np.isfinite(ic_vals)]
    if len(ic_vals) == 0:
        raise ValueError("IC computation produced no finite values")
    mean_ic = float(np.mean(ic_vals))
    ic_std = float(np.std(ic_vals, ddof=1)) if len(ic_vals) > 1 else float("nan")
    ic_t = float(mean_ic / (ic_std / np.sqrt(len(ic_vals)))) if ic_std and np.isfinite(ic_std) and ic_std > 0 else float("nan")
    ic_p = float(2 * (1 - st.t.cdf(abs(ic_t), df=max(1, len(ic_vals) - 1)))) if np.isfinite(ic_t) else float("nan")

    ic_ts = [{"date": str(idx), "ic": float(v)} for idx, v in ic.iloc[:, 0].items() if np.isfinite(float(v))]

    mean_ret, _ = perf.mean_return_by_quantile(factor_data, by_date=False, by_group=False, demeaned=True, group_adjust=False)
    # mean_ret: MultiIndex (quantile) x columns (periods)
    quantile_returns: Dict[str, Dict[str, float]] = {}
    for col in mean_ret.columns:
        key = str(col)
        quantile_returns[key] = {}
        for q, v in mean_ret[col].items():
            quantile_returns[key][str(int(q))] = float(v)

    f_rets = perf.factor_returns(factor_data, demeaned=True, group_adjust=False, equal_weight=False, by_asset=False)
    factor_weighted_returns: Dict[str, Any] = {}
    for col in f_rets.columns:
        s = f_rets[col].dropna()
        factor_weighted_returns[str(col)] = {
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)) if len(s) > 1 else float("nan"),
            "series": [{"date": str(i), "value": float(v)} for i, v in s.iloc[:500].items()],
        }

    turnover_by_q: Dict[str, float] = {}
    qf = factor_data["factor_quantile"]
    for q in range(1, quantiles + 1):
        try:
            tser = perf.quantile_turnover(qf, quantile=q, period=1).dropna()
            turnover_by_q[str(q)] = float(tser.mean()) if len(tser) else float("nan")
        except Exception:
            turnover_by_q[str(q)] = float("nan")
    mean_turnover = float(np.nanmean(list(turnover_by_q.values())))

    autoc = perf.factor_rank_autocorrelation(factor_data, period=1).dropna()
    autoc_mean = float(autoc.mean()) if len(autoc) else float("nan")

    interp = []
    interp.append(f"Mean IC={mean_ic:.4g} (p={ic_p:.4g}).")
    if mean_ic > 0.02 and (np.isfinite(ic_p) and ic_p < 0.05):
        interp.append("Factor shows statistically significant predictive power (in-sample IC).")
    elif abs(mean_ic) < 0.01:
        interp.append("Factor shows weak predictive power by IC.")
    else:
        interp.append("Factor predictive power is inconclusive by IC.")
    if np.isfinite(mean_turnover):
        interp.append(f"Mean turnover={mean_turnover:.3g} (lower implies more stable constituents).")

    return {
        "information_coefficient": {
            "mean_ic": mean_ic,
            "ic_std": ic_std,
            "ic_t_stat": ic_t,
            "ic_pvalue": ic_p,
            "ic_time_series": ic_ts,
        },
        "quantile_returns": quantile_returns,
        "factor_weighted_returns": factor_weighted_returns,
        "turnover": {"mean_turnover": mean_turnover, "turnover_by_quantile": turnover_by_q},
        "autocorrelation": autoc_mean,
        "interpretation": " ".join(interp),
    }

