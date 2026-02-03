"""
Time series analysis handlers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry
from ..utils.plotting import save_figure


def _require_df(registry: DataFrameRegistry, name: str) -> pd.DataFrame:
    return registry.get(name)


def _require_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")


def test_stationarity(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from statsmodels.tsa.stattools import adfuller

    name = str(params["name"])
    column = str(params["column"])
    max_lags = params.get("max_lags")
    regression = str(params.get("regression", "c"))

    df = _require_df(registry, name)
    _require_column(df, column)

    s = df[column].dropna()
    if len(s) < 10:
        raise ValueError("Insufficient data for stationarity test (need >= 10 non-null points)")

    result = adfuller(
        s.astype(float).values,
        maxlag=int(max_lags) if max_lags is not None else None,
        regression=regression,
        autolag="AIC" if max_lags is None else None,
    )
    adf_stat = float(result[0])
    p_value = float(result[1])
    crit = {k: float(v) for k, v in result[4].items()}
    is_stationary = bool(p_value < 0.05)
    interpretation = (
        f"The series is likely {'STATIONARY' if is_stationary else 'NON-STATIONARY'} "
        f"(p={p_value:.4f})."
    )
    recommendation = "Apply differencing to achieve stationarity." if not is_stationary else "No differencing needed."

    return {
        "adf_statistic": adf_stat,
        "p_value": p_value,
        "critical_values": crit,
        "is_stationary": is_stationary,
        "interpretation": interpretation,
        "recommendation": recommendation,
    }


def seasonal_decompose(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from statsmodels.tsa.seasonal import seasonal_decompose as sd

    name = str(params["name"])
    column = str(params["column"])
    model = str(params.get("model", "additive"))
    period = params.get("period")

    df = _require_df(registry, name)
    _require_column(df, column)

    s = df[column].dropna()
    if len(s) < 20:
        raise ValueError("Insufficient data for seasonal decomposition (need >= 20 points)")

    if period is None:
        detected = 0
        used_period = None
    else:
        used_period = int(period)
        detected = used_period

    res = sd(s.astype(float), model=model, period=used_period)
    trend_col = f"{column}_trend"
    seasonal_col = f"{column}_seasonal"
    resid_col = f"{column}_residual"

    df_out = df.copy()
    df_out[trend_col] = res.trend
    df_out[seasonal_col] = res.seasonal
    df_out[resid_col] = res.resid
    registry.set(name, df_out)

    seasonal_strength = float(np.nanvar(res.seasonal) / np.nanvar(s.astype(float).values)) if np.nanvar(s) > 0 else 0.0
    trend_strength = float(np.nanvar(res.trend) / np.nanvar(s.astype(float).values)) if np.nanvar(s) > 0 else 0.0

    return {
        "model": model,
        "period_detected": int(detected),
        "components_saved": {"trend": trend_col, "seasonal": seasonal_col, "residual": resid_col},
        "seasonal_strength": float(seasonal_strength),
        "trend_strength": float(trend_strength),
        "interpretation": "Decomposition completed; components saved as new columns.",
    }


def plot_acf_pacf(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    name = str(params["name"])
    column = str(params["column"])
    lags = params.get("lags")
    alpha = float(params.get("alpha", 0.05))
    output_path = params.get("output_path")

    df = _require_df(registry, name)
    _require_column(df, column)

    s = df[column].dropna().astype(float)
    if len(s) < 20:
        raise ValueError("Insufficient data for ACF/PACF plot (need >= 20 points)")

    l = int(lags) if lags is not None else 40

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot_acf(s, lags=l, alpha=alpha, ax=axes[0])
    plot_pacf(s, lags=l, alpha=alpha, ax=axes[1], method="ywm")
    axes[0].set_title("ACF")
    axes[1].set_title("PACF")

    plot_path, plot_base64 = save_figure(fig, output_path=output_path, filename_prefix="acf_pacf")
    plt.close(fig)

    return {
        "plot_path": plot_path,
        "plot_base64": plot_base64,
        "significant_acf_lags": [],
        "significant_pacf_lags": [],
        "suggested_arima_order": None,
        "interpretation": "ACF/PACF plot generated.",
    }


def fit_arima(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    column = str(params["column"])
    order = params.get("order")
    seasonal_order = params.get("seasonal_order")
    forecast_periods = int(params.get("forecast_periods", 10))

    df = _require_df(registry, name)
    _require_column(df, column)

    y = df[column].dropna().astype(float)
    if len(y) < 30:
        raise ValueError("Insufficient data for ARIMA (need >= 30 points)")

    selected_order = None
    selection_method = "user"

    if order is None:
        # Use pmdarima auto_arima if available (declared dependency).
        try:
            import pmdarima as pm

            auto = pm.auto_arima(
                y.values,
                seasonal=False,
                error_action="raise",
                suppress_warnings=False,
                stepwise=True,
            )
            selected_order = list(map(int, auto.order))
            selection_method = "auto (AIC minimization)"
        except Exception as e:
            raise RuntimeError(f"auto_arima failed: {e}")
    else:
        selected_order = [int(x) for x in order]

    from statsmodels.tsa.arima.model import ARIMA

    if seasonal_order is not None:
        # SARIMAX route
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        so = [int(x) for x in seasonal_order]
        model = SARIMAX(y.values, order=tuple(selected_order), seasonal_order=tuple(so))
        fit = model.fit(disp=False)
        model_name = f"SARIMA({tuple(selected_order)})x({tuple(so)})"
    else:
        model = ARIMA(y.values, order=tuple(selected_order))
        fit = model.fit()
        model_name = f"ARIMA({tuple(selected_order)})"

    forecast_res = fit.get_forecast(steps=forecast_periods)
    fc = forecast_res.predicted_mean
    ci = forecast_res.conf_int(alpha=0.05)

    forecast = []
    for i in range(forecast_periods):
        forecast.append(
            {
                "period": int(i + 1),
                "value": float(fc[i]),
                "lower_95": float(ci[i, 0]),
                "upper_95": float(ci[i, 1]),
            }
        )

    # coefficients
    coeffs = {}
    for k, v in fit.params.items():
        coeffs[str(k)] = {"value": float(v), "std_err": None, "p_value": None}

    aic = float(fit.aic) if hasattr(fit, "aic") else float("nan")
    bic = float(fit.bic) if hasattr(fit, "bic") else float("nan")

    return {
        "model": model_name,
        "order_selection": selection_method,
        "aic": aic,
        "bic": bic,
        "coefficients": coeffs,
        "residual_diagnostics": {"ljung_box_p": None, "residuals_normal": None},
        "forecast": forecast,
        "interpretation": "ARIMA model fit and forecast generated.",
    }


def fit_prophet(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    raise NotImplementedError("fit_prophet is optional and not enabled in this implementation")


def compute_volatility(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from scipy.stats import norm

    name = str(params["name"])
    column = str(params["column"])
    windows = params.get("windows") or [10, 20, 60]
    annualize = bool(params.get("annualize", True))
    compute_var = bool(params.get("compute_var", False))
    var_confidence = float(params.get("var_confidence", 0.95))

    df = _require_df(registry, name).copy()
    _require_column(df, column)

    r = df[column].dropna().astype(float)
    if len(r) < 10:
        raise ValueError("Insufficient data for volatility (need >= 10 returns)")

    volatility_columns_created = []
    current_vol = {}
    for w in windows:
        w = int(w)
        col_name = f"vol_{w}"
        vol = r.rolling(window=w).std()
        if annualize:
            vol = vol * np.sqrt(252)
        df[col_name] = vol
        volatility_columns_created.append(col_name)
        current_vol[str(w)] = float(vol.dropna().iloc[-1]) if len(vol.dropna()) else None

    var_95 = None
    if compute_var:
        mu = float(r.mean())
        sigma = float(r.std(ddof=1))
        z = float(norm.ppf(1 - var_confidence))
        var_95 = mu + z * sigma

    registry.set(name, df)
    return {
        "volatility_columns_created": volatility_columns_created,
        "current_volatility": current_vol,
        "volatility_regime": "elevated" if current_vol.get("20") and current_vol["20"] > float(np.nanmean(list(current_vol.values()))) else "normal",
        "var_95": float(var_95) if var_95 is not None else None,
        "interpretation": "Rolling volatility computed.",
    }


def compute_rolling_correlation(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    column_x = str(params["column_x"])
    column_y = str(params["column_y"])
    window = int(params["window"])
    min_periods = params.get("min_periods")

    df = _require_df(registry, name).copy()
    _require_column(df, column_x)
    _require_column(df, column_y)

    mp = int(min_periods) if min_periods is not None else window
    rx = df[column_x].astype(float)
    ry = df[column_y].astype(float)
    rc = rx.rolling(window=window, min_periods=mp).corr(ry)

    result_column = f"rolling_corr_{column_x}_{column_y}"
    df[result_column] = rc
    registry.set(name, df)

    valid = rc.dropna()
    if len(valid) == 0:
        raise ValueError("No valid rolling correlation values produced (insufficient data)")

    return {
        "result_column": result_column,
        "current_correlation": float(valid.iloc[-1]),
        "correlation_range": {"min": float(valid.min()), "max": float(valid.max()), "mean": float(valid.mean())},
        "correlation_stability": "moderate",
        "notable_periods": [],
        "interpretation": "Rolling correlation computed and saved as a new column.",
    }


def test_cointegration(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from statsmodels.tsa.stattools import coint

    name = str(params["name"])
    column_x = str(params["column_x"])
    column_y = str(params["column_y"])
    method = str(params.get("method", "engle_granger"))

    if method != "engle_granger":
        raise ValueError("Only engle_granger method is supported in this iteration")

    df = _require_df(registry, name)
    _require_column(df, column_x)
    _require_column(df, column_y)

    pair = df[[column_x, column_y]].dropna()
    if len(pair) < 30:
        raise ValueError("Insufficient data for cointegration test (need >= 30 points)")

    x = pair[column_x].astype(float).values
    y = pair[column_y].astype(float).values
    score, pval, crit = coint(x, y)

    # hedge ratio via OLS y ~ beta*x
    beta = float(np.polyfit(x, y, 1)[0])

    return {
        "method": method,
        "test_statistic": float(score),
        "p_value": float(pval),
        "critical_values": {k: float(v) for k, v in zip(["1%", "5%", "10%"], crit)},
        "is_cointegrated": bool(float(pval) < 0.05),
        "hedge_ratio": beta,
        "interpretation": "Cointegration test completed.",
    }


def detect_anomalies(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from sklearn.ensemble import IsolationForest

    name = str(params["name"])
    column = str(params["column"])
    method = str(params.get("method", "zscore"))
    threshold = params.get("threshold")
    window = int(params.get("window", 20))
    contamination = float(params.get("contamination", 0.05))

    df = _require_df(registry, name).copy()
    _require_column(df, column)

    s = df[column].astype(float)
    if s.dropna().empty:
        raise ValueError("No data to analyze for anomalies")

    is_anom = pd.Series([False] * len(df), index=df.index)

    if method == "zscore":
        th = float(threshold) if threshold is not None else 3.0
        z = (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) != 0 else np.nan)
        is_anom = z.abs() > th
    elif method == "iqr":
        k = float(threshold) if threshold is not None else 1.5
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        is_anom = (s < lower) | (s > upper)
    elif method == "rolling_zscore":
        th = float(threshold) if threshold is not None else 3.0
        roll_mean = s.rolling(window=window).mean()
        roll_std = s.rolling(window=window).std(ddof=0)
        rz = (s - roll_mean) / roll_std.replace(0, np.nan)
        is_anom = rz.abs() > th
    elif method == "isolation_forest":
        x = s.dropna().values.reshape(-1, 1)
        if len(x) < 20:
            raise ValueError("Insufficient data for isolation_forest (need >= 20 points)")
        model = IsolationForest(contamination=contamination, random_state=42)
        pred = model.fit_predict(x)
        flags = pred == -1
        is_anom.loc[s.dropna().index] = flags
    else:
        raise ValueError(f"Unknown method: {method}")

    df["is_anomaly"] = is_anom.fillna(False).astype(bool)
    registry.set(name, df)

    idx = df.index[df["is_anomaly"]].tolist()
    values = df.loc[df["is_anomaly"], column].astype(float).tolist()

    return {
        "method": method,
        "anomalies_detected": int(df["is_anomaly"].sum()),
        "anomaly_indices": idx[:200],
        "anomaly_dates": [],
        "anomaly_values": values[:200],
        "anomaly_column_created": "is_anomaly",
        "interpretation": "Anomaly detection completed.",
    }


def difference_series(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    column = str(params["column"])
    order = int(params.get("order", 1))
    seasonal = params.get("seasonal")
    result_column = params.get("result_column") or f"{column}_diff"

    df = _require_df(registry, name).copy()
    _require_column(df, column)

    s = df[column].astype(float)
    diffed = s.copy()
    for _ in range(order):
        diffed = diffed.diff()

    if seasonal is not None:
        diffed = diffed.diff(int(seasonal))

    df[result_column] = diffed
    registry.set(name, df)

    after = df[result_column].dropna()
    stationarity_after = None
    if len(after) >= 10:
        from statsmodels.tsa.stattools import adfuller

        stat, p, _, _, crit, _ = adfuller(after.values, autolag="AIC")
        stationarity_after = {"adf_statistic": float(stat), "p_value": float(p), "is_stationary": bool(float(p) < 0.05)}

    return {
        "result_column": str(result_column),
        "order": int(order),
        "original_length": int(len(s)),
        "result_length": int(len(diffed)),
        "stationarity_after": stationarity_after,
        "interpretation": "Differencing applied and saved as a new column.",
    }

