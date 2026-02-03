"""
GARCH-family volatility modeling.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from ..registry import DataFrameRegistry


def _get_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) < 30:
        raise ValueError("returns series must contain at least 30 non-null numeric values")
    return s


def _parse_arch_params(params: pd.Series) -> Dict[str, Any]:
    omega = float(params.get("omega", np.nan)) if "omega" in params else float("nan")
    alpha: List[float] = []
    beta: List[float] = []
    gamma: List[float] = []
    nu: Optional[float] = None

    for k, v in params.items():
        ks = str(k)
        if ks.startswith("alpha["):
            alpha.append(float(v))
        elif ks.startswith("beta["):
            beta.append(float(v))
        elif ks.startswith("gamma["):
            gamma.append(float(v))
        elif ks in {"nu", "eta"}:
            nu = float(v)

    return {
        "omega": omega if not np.isnan(omega) else None,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "nu": nu,
    }


def _persistence(alpha: List[float], beta: List[float]) -> Optional[float]:
    if not alpha and not beta:
        return None
    return float(np.sum(alpha) + np.sum(beta))


def _half_life(persistence: Optional[float]) -> Optional[float]:
    if persistence is None:
        return None
    if persistence <= 0 or persistence >= 1:
        return None
    return float(np.log(0.5) / np.log(persistence))


def _build_model_args(model_type: str, p: int, q: int) -> Dict[str, Any]:
    model_type_u = model_type.upper()
    if model_type_u == "GARCH":
        return {"vol": "GARCH", "p": p, "o": 0, "q": q, "power": 2.0}
    if model_type_u == "EGARCH":
        return {"vol": "EGARCH", "p": p, "o": 0, "q": q}
    if model_type_u == "GJR-GARCH":
        return {"vol": "GARCH", "p": p, "o": 1, "q": q, "power": 2.0}
    if model_type_u == "TGARCH":
        return {"vol": "GARCH", "p": p, "o": 1, "q": q, "power": 1.0}
    raise ValueError("model_type must be one of: GARCH, EGARCH, GJR-GARCH, TGARCH")


def _mean_model_args(mean_model: str) -> Dict[str, Any]:
    mm = mean_model.lower()
    if mm == "zero":
        return {"mean": "Zero"}
    if mm == "constant":
        return {"mean": "Constant"}
    if mm == "ar":
        return {"mean": "AR", "lags": 1}
    raise ValueError("mean_model must be one of: Zero, Constant, AR")


def fit_garch_model(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from arch import arch_model

    dataframe_name = str(params["dataframe_name"])
    returns_column = str(params["returns_column"])
    model_type = str(params.get("model_type", "GARCH"))
    p = int(params.get("p", 1))
    q = int(params.get("q", 1))
    mean_model = str(params.get("mean_model", "Constant"))
    distribution = str(params.get("distribution", "normal"))
    forecast_horizon = int(params.get("forecast_horizon", 5))

    if p <= 0 or q <= 0:
        raise ValueError("p and q must be > 0")
    if forecast_horizon <= 0:
        raise ValueError("forecast_horizon must be > 0")

    df = registry.get(dataframe_name)
    rets = _get_series(df, returns_column)

    model_kwargs = {}
    model_kwargs.update(_mean_model_args(mean_model))
    model_kwargs.update(_build_model_args(model_type, p=p, q=q))
    model_kwargs["dist"] = distribution

    am = arch_model(rets, **model_kwargs)
    res = am.fit(disp="off")

    parsed = _parse_arch_params(res.params)
    pers = _persistence(parsed["alpha"], parsed["beta"])

    # Forecast variance/volatility.
    f = res.forecast(horizon=forecast_horizon)
    var_fc = f.variance.iloc[-1].to_numpy(dtype=float)
    vol_fc = np.sqrt(np.maximum(var_fc, 0.0))
    z = float(stats.norm.ppf(0.975))
    ci = {
        "95": {"lower": (-(z * vol_fc)).tolist(), "upper": (z * vol_fc).tolist()},
    }

    interp = []
    if pers is not None:
        interp.append(f"Estimated persistence (sum alpha+beta) is {pers:.4f}.")
        hl = _half_life(pers)
        if hl is not None:
            interp.append(f"Volatility shock half-life is ~{hl:.2f} periods.")
        if pers >= 0.98:
            interp.append("Very persistent volatility dynamics (near-integrated).")
        elif pers >= 0.9:
            interp.append("Persistent volatility clustering.")
        else:
            interp.append("Less persistent volatility dynamics.")

    return {
        "parameters": parsed,
        "diagnostics": {
            "aic": float(res.aic),
            "bic": float(res.bic),
            "log_likelihood": float(res.loglikelihood),
            "persistence": pers,
            "half_life": _half_life(pers),
        },
        "conditional_volatility": pd.Series(res.conditional_volatility, index=rets.index).astype(float).tolist(),
        "forecasts": {
            "volatility": vol_fc.astype(float).tolist(),
            "variance": var_fc.astype(float).tolist(),
            "confidence_intervals": ci,
        },
        "interpretation": " ".join(interp) if interp else "Model fit completed.",
    }


def _garch_var_normal(sigma: float, level: float) -> Tuple[float, float]:
    if level <= 0 or level >= 1:
        raise ValueError("confidence_levels must be in (0, 1)")
    z = float(stats.norm.ppf(1 - level))
    var = z * sigma
    cvar = -sigma * float(stats.norm.pdf(z)) / (1 - level)
    return float(var), float(cvar)


def compute_garch_var(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from arch import arch_model

    dataframe_name = str(params["dataframe_name"])
    returns_column = str(params["returns_column"])
    confidence_levels = params.get("confidence_levels", [0.95, 0.99])
    garch_model = str(params.get("garch_model", "GJR-GARCH"))
    horizon = int(params.get("horizon", 1))

    if not isinstance(confidence_levels, list) or len(confidence_levels) == 0:
        raise ValueError("confidence_levels must be a non-empty array")
    if horizon <= 0:
        raise ValueError("horizon must be > 0")

    df = registry.get(dataframe_name)
    rets = _get_series(df, returns_column)

    # Fit a simple volatility model for VaR use. Mean is set to constant; errors normal for closed-form VaR.
    mk = _build_model_args(garch_model, p=1, q=1)
    am = arch_model(rets, mean="Constant", dist="normal", **mk)
    res = am.fit(disp="off")

    f = res.forecast(horizon=horizon)
    var_fc = f.variance.iloc[-1].to_numpy(dtype=float)
    sigma_h = float(np.sqrt(np.maximum(np.sum(var_fc), 0.0)))
    current_sigma = float(pd.Series(res.conditional_volatility).iloc[-1])

    var_out: Dict[str, float] = {}
    cvar_out: Dict[str, float] = {}
    for lvl in confidence_levels:
        lf = float(lvl)
        v, cv = _garch_var_normal(sigma_h, lf)
        var_out[str(lf)] = v
        cvar_out[str(lf)] = cv

    return {
        "var": var_out,
        "cvar": cvar_out,
        "current_volatility": current_sigma,
    }

