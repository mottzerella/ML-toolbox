"""
Risk-adjusted performance metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _as_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (float, int, np.floating, np.integer)):
        if np.isnan(x):
            return None
        return float(x)
    try:
        xf = float(x)
    except Exception:
        return None
    if np.isnan(xf):
        return None
    return float(xf)


def _get_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) < 2:
        raise ValueError("returns series must contain at least 2 non-null numeric values")
    return s


def _interpret_metric(metric: str, value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    if metric in {"sharpe", "sortino", "calmar", "information_ratio"}:
        if value >= 2:
            return "Very strong risk-adjusted performance."
        if value >= 1:
            return "Strong risk-adjusted performance."
        if value >= 0:
            return "Modest risk-adjusted performance."
        return "Negative risk-adjusted performance."
    if metric in {"max_drawdown"}:
        if value <= -0.5:
            return "Very large peak-to-trough loss observed."
        if value <= -0.2:
            return "Material drawdown observed."
        return "Relatively contained drawdowns."
    if metric in {"var", "cvar"}:
        return "Tail loss estimate at the requested confidence level (more negative implies larger tail losses)."
    if metric == "volatility":
        return "Dispersion of returns (higher implies more variability)."
    if metric == "skewness":
        return "Asymmetry of returns (positive implies longer right tail; negative implies longer left tail)."
    if metric == "kurtosis":
        return "Tail heaviness relative to normal (higher implies fatter tails)."
    if metric == "win_rate":
        if value >= 0.6:
            return "High fraction of positive-return periods."
        if value >= 0.5:
            return "Moderate fraction of positive-return periods."
        return "Low fraction of positive-return periods."
    if metric in {"alpha"}:
        return "Estimated excess return versus benchmark given beta exposure (annualized per periods_per_year)."
    if metric in {"beta"}:
        if abs(value) < 0.5:
            return "Low sensitivity to benchmark movements."
        if abs(value) < 1.5:
            return "Moderate sensitivity to benchmark movements."
        return "High sensitivity to benchmark movements."
    return None


def compute_performance_metrics(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import quantstats.stats as qs_stats

    dataframe_name = str(params["dataframe_name"])
    returns_column = str(params["returns_column"])
    benchmark_column = params.get("benchmark_column")
    risk_free_rate = float(params.get("risk_free_rate", 0.0))
    periods_per_year = int(params.get("periods_per_year", 252))
    metrics_req = params.get("metrics", ["all"])
    var_confidence = float(params.get("var_confidence", 0.95))

    df = registry.get(dataframe_name)
    rets = _get_series(df, returns_column)
    bench = None
    if benchmark_column is not None:
        bench = _get_series(df, str(benchmark_column))
        aligned = pd.concat([rets, bench], axis=1, join="inner").dropna()
        if len(aligned) < 2:
            raise ValueError("returns and benchmark must have at least 2 aligned non-null values")
        rets = aligned.iloc[:, 0]
        bench = aligned.iloc[:, 1]

    warnings: List[str] = []
    if len(rets) < 30:
        warnings.append("returns series has < 30 observations; ratio estimates may be unstable")
    if float(rets.std(ddof=1)) == 0.0:
        warnings.append("returns series has zero variance; many ratios will be undefined")

    if not isinstance(metrics_req, list) or len(metrics_req) == 0:
        raise ValueError("metrics must be a non-empty array")
    requested = set(str(m) for m in metrics_req)
    if "all" in requested:
        requested = {
            "sharpe",
            "sortino",
            "calmar",
            "omega",
            "max_drawdown",
            "avg_drawdown",
            "drawdown_duration",
            "var",
            "cvar",
            "volatility",
            "skewness",
            "kurtosis",
            "tail_ratio",
            "gain_to_pain",
            "profit_factor",
            "win_rate",
            "best",
            "worst",
            "avg_return",
            "avg_win",
            "avg_loss",
            "kelly_criterion",
            "alpha",
            "beta",
            "information_ratio",
            "treynor_ratio",
        }

    out: Dict[str, Optional[float]] = {}

    def _safe(metric: str, fn) -> None:
        try:
            out[metric] = _as_float(fn())
        except Exception as e:
            out[metric] = None
            warnings.append(f"{metric} failed: {type(e).__name__}: {e}")

    if "sharpe" in requested:
        _safe("sharpe", lambda: qs_stats.sharpe(rets, rf=risk_free_rate, periods=periods_per_year, annualize=True))
    if "sortino" in requested:
        _safe("sortino", lambda: qs_stats.sortino(rets, rf=risk_free_rate, periods=periods_per_year, annualize=True))
    if "calmar" in requested:
        _safe("calmar", lambda: qs_stats.calmar(rets, periods=periods_per_year))
    if "omega" in requested:
        _safe("omega", lambda: qs_stats.omega(rets, rf=risk_free_rate, required_return=0.0, periods=periods_per_year))
    if "max_drawdown" in requested:
        _safe("max_drawdown", lambda: qs_stats.max_drawdown(rets))
    if "avg_drawdown" in requested:
        _safe(
            "avg_drawdown",
            lambda: float(qs_stats.to_drawdown_series(rets).mean()) if len(rets) else np.nan,
        )
    if "drawdown_duration" in requested:
        def _dd_duration() -> Optional[float]:
            dd = qs_stats.to_drawdown_series(rets)
            if len(dd) == 0:
                return None
            no_dd = (dd == 0).astype(int)
            run = 0
            max_run = 0
            for v in no_dd.values:
                if v == 1:
                    run = 0
                else:
                    run += 1
                    max_run = max(max_run, run)
            return float(max_run)

        _safe("drawdown_duration", _dd_duration)
    if "var" in requested:
        _safe("var", lambda: qs_stats.value_at_risk(rets, confidence=var_confidence))
    if "cvar" in requested:
        _safe("cvar", lambda: qs_stats.conditional_value_at_risk(rets, confidence=var_confidence))
    if "volatility" in requested:
        _safe("volatility", lambda: qs_stats.volatility(rets, periods=periods_per_year, annualize=True))
    if "skewness" in requested:
        _safe("skewness", lambda: qs_stats.skew(rets, prepare_returns=True))
    if "kurtosis" in requested:
        _safe("kurtosis", lambda: qs_stats.kurtosis(rets, prepare_returns=True))
    if "tail_ratio" in requested:
        _safe("tail_ratio", lambda: qs_stats.tail_ratio(rets, cutoff=var_confidence))
    if "gain_to_pain" in requested:
        _safe("gain_to_pain", lambda: qs_stats.gain_to_pain_ratio(rets, rf=risk_free_rate, resolution="D"))
    if "profit_factor" in requested:
        _safe("profit_factor", lambda: qs_stats.profit_factor(rets))
    if "win_rate" in requested:
        _safe("win_rate", lambda: qs_stats.win_rate(rets))
    if "best" in requested:
        _safe("best", lambda: qs_stats.best(rets))
    if "worst" in requested:
        _safe("worst", lambda: qs_stats.worst(rets))
    if "avg_return" in requested:
        _safe("avg_return", lambda: qs_stats.avg_return(rets))
    if "avg_win" in requested:
        _safe("avg_win", lambda: qs_stats.avg_win(rets))
    if "avg_loss" in requested:
        _safe("avg_loss", lambda: qs_stats.avg_loss(rets))
    if "kelly_criterion" in requested:
        _safe("kelly_criterion", lambda: qs_stats.kelly_criterion(rets))

    if bench is not None:
        if "alpha" in requested or "beta" in requested:
            def _greeks():
                g = qs_stats.greeks(rets, bench, periods=float(periods_per_year), prepare_returns=True)
                return float(g.get("alpha", np.nan)), float(g.get("beta", np.nan))

            try:
                alpha_v, beta_v = _greeks()
                if "alpha" in requested:
                    out["alpha"] = _as_float(alpha_v)
                if "beta" in requested:
                    out["beta"] = _as_float(beta_v)
            except Exception as e:
                if "alpha" in requested:
                    out["alpha"] = None
                if "beta" in requested:
                    out["beta"] = None
                warnings.append(f"alpha/beta failed: {type(e).__name__}: {e}")

        if "information_ratio" in requested:
            _safe("information_ratio", lambda: qs_stats.information_ratio(rets, bench))
        if "treynor_ratio" in requested:
            _safe("treynor_ratio", lambda: qs_stats.treynor_ratio(rets, bench, periods=float(periods_per_year), rf=risk_free_rate))
    else:
        for m in ("alpha", "beta", "information_ratio", "treynor_ratio"):
            if m in requested:
                out[m] = None
                warnings.append(f"{m} requires benchmark_column")

    interpretation: Dict[str, Optional[str]] = {k: _interpret_metric(k, v) for k, v in out.items()}

    return {"metrics": out, "interpretation": interpretation, "warnings": warnings}

