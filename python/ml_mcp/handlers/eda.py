"""
Exploratory data analysis handlers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry
from ..utils.plotting import save_figure


def _require_df(registry: DataFrameRegistry, name: str) -> pd.DataFrame:
    return registry.get(name)


def _numeric_cols(df: pd.DataFrame, columns: Optional[List[str]] = None) -> List[str]:
    cols = columns if columns is not None else df.columns.tolist()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    return num


def _interpret_skew_kurt(skew: float, kurt: float) -> str:
    if abs(skew) < 0.5 and abs(kurt) < 1.0:
        return "Approximately normal distribution"
    if skew >= 0.5:
        return "Positively skewed distribution"
    if skew <= -0.5:
        return "Negatively skewed distribution"
    return "Non-normal distribution"


def summarize_statistics(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    columns = params.get("columns")
    percentiles = params.get("percentiles")
    include_distribution = bool(params.get("include_distribution", True))

    df = _require_df(registry, name)
    num_cols = _numeric_cols(df, columns)
    if not num_cols:
        raise ValueError("No numeric columns available for summarize_statistics")

    pct = percentiles if percentiles is not None else [25, 50, 75]
    pct = [float(p) for p in pct]

    from scipy import stats

    out: Dict[str, Any] = {"statistics": {}}
    for col in num_cols:
        s = df[col].dropna().astype(float)
        if len(s) == 0:
            continue

        desc = s.describe(percentiles=[p / 100.0 for p in pct])
        entry: Dict[str, Any] = {
            "count": int(desc["count"]),
            "mean": float(desc["mean"]),
            "std": float(desc["std"]) if not np.isnan(desc["std"]) else 0.0,
            "min": float(desc["min"]),
            "max": float(desc["max"]),
        }

        for p in pct:
            key = f"{int(p)}%"
            if key in desc:
                entry[key] = float(desc[key])

        if include_distribution:
            skew = float(stats.skew(s))
            kurt = float(stats.kurtosis(s))
            entry["skewness"] = skew
            entry["kurtosis"] = kurt
            entry["interpretation"] = _interpret_skew_kurt(skew, kurt)

        out["statistics"][col] = entry

    return out


def value_counts(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    column = str(params["column"])
    normalize = bool(params.get("normalize", False))
    top_n = params.get("top_n")
    include_cumulative = bool(params.get("include_cumulative", False))

    df = _require_df(registry, name)
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")

    vc = df[column].value_counts(dropna=False, normalize=normalize)
    if top_n is not None:
        vc = vc.head(int(top_n))

    dist: List[Dict[str, Any]] = []
    cumulative = 0.0
    for val, count in vc.items():
        if normalize:
            pct = float(count) * 100.0
            cnt = int(round(float(count) * len(df)))
        else:
            cnt = int(count)
            pct = float(count) / len(df) * 100.0 if len(df) > 0 else 0.0

        cumulative += pct
        item: Dict[str, Any] = {"value": None if pd.isna(val) else str(val), "count": cnt, "percentage": round(pct, 4)}
        if include_cumulative:
            item["cumulative"] = round(cumulative, 4)
        dist.append(item)

    return {
        "column": column,
        "unique_count": int(df[column].nunique(dropna=False)),
        "distribution": dist,
    }


def compute_correlation_matrix(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    columns = params.get("columns")
    method = str(params.get("method", "pearson"))
    min_periods = params.get("min_periods")

    df = _require_df(registry, name)
    num_cols = _numeric_cols(df, columns)
    if len(num_cols) < 2:
        raise ValueError("Need at least 2 numeric columns for correlation matrix")

    mp = int(min_periods) if min_periods is not None else 1
    corr = df[num_cols].corr(method=method, min_periods=mp)

    matrix: Dict[str, Dict[str, float]] = {
        str(r): {str(c): float(corr.loc[r, c]) for c in corr.columns} for r in corr.index
    }

    strong: List[Dict[str, Any]] = []
    threshold = 0.7
    seen = set()
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1 :]:
            val = float(corr.loc[a, b])
            if np.isnan(val):
                continue
            if abs(val) >= threshold:
                key = tuple(sorted((str(a), str(b))))
                if key in seen:
                    continue
                seen.add(key)
                interp = "Very strong positive" if val > 0.9 else "Strong positive" if val > 0 else "Strong negative"
                strong.append({"pair": [str(a), str(b)], "correlation": val, "interpretation": interp})

    interpretation = (
        "Strong correlations detected; consider multicollinearity checks."
        if strong
        else "No strong correlations detected at the configured threshold."
    )

    return {
        "method": method,
        "matrix": matrix,
        "strong_correlations": strong,
        "interpretation": interpretation,
    }


def plot_distribution(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

    name = str(params["name"])
    column = str(params["column"])
    plot_type = str(params.get("plot_type", "both"))
    bins = params.get("bins")
    title = params.get("title")
    output_path = params.get("output_path")

    df = _require_df(registry, name)
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")

    s = df[column].dropna()
    if len(s) == 0:
        raise ValueError("No data to plot")

    fig, ax = plt.subplots(figsize=(7, 4))
    if plot_type in ("histogram", "both"):
        sns.histplot(s, bins=int(bins) if bins is not None else None, kde=(plot_type == "both"), ax=ax)
    elif plot_type == "kde":
        sns.kdeplot(s, ax=ax)
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}")

    ax.set_title(title or f"Distribution: {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    plot_path, plot_base64 = save_figure(fig, output_path=output_path, filename_prefix=f"dist_{column}")
    plt.close(fig)

    skew = float(stats.skew(s.astype(float)))
    kurt = float(stats.kurtosis(s.astype(float)))
    shape = _interpret_skew_kurt(skew, kurt)

    return {
        "plot_path": plot_path,
        "plot_base64": plot_base64,
        "statistics": {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "mode": float(s.mode().iloc[0]) if len(s.mode()) > 0 else float("nan"),
            "distribution_shape": shape.lower().replace(" ", "_"),
        },
    }


def plot_boxplot(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    name = str(params["name"])
    columns = params.get("columns")
    group_by = params.get("group_by")
    show_outliers = bool(params.get("show_outliers", True))
    output_path = params.get("output_path")

    df = _require_df(registry, name)
    if not isinstance(columns, list) or len(columns) == 0:
        raise ValueError("columns must be a non-empty list")

    num_cols = _numeric_cols(df, [str(c) for c in columns])
    if not num_cols:
        raise ValueError("No numeric columns provided for boxplot")

    fig, ax = plt.subplots(figsize=(8, 4))
    if group_by:
        if group_by not in df.columns:
            raise KeyError(f"group_by column '{group_by}' not found")
        # Melt for seaborn
        melted = df[[group_by] + num_cols].melt(id_vars=[group_by], var_name="variable", value_name="value")
        sns.boxplot(data=melted, x="variable", y="value", hue=group_by, showfliers=show_outliers, ax=ax)
    else:
        sns.boxplot(data=df[num_cols], showfliers=show_outliers, ax=ax)

    ax.set_title("Boxplot")
    plot_path, plot_base64 = save_figure(fig, output_path=output_path, filename_prefix="boxplot")
    plt.close(fig)

    outlier_summary: Dict[str, Any] = {}
    for col in num_cols:
        s = df[col].dropna().astype(float)
        if len(s) == 0:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((s < lower) | (s > upper)).sum())
        outlier_summary[col] = {
            "outlier_count": outlier_count,
            "iqr": float(iqr),
            "lower_fence": lower,
            "upper_fence": upper,
        }

    return {
        "plot_path": plot_path,
        "plot_base64": plot_base64,
        "outlier_summary": outlier_summary,
    }


def plot_scatter(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

    name = str(params["name"])
    x_column = str(params["x_column"])
    y_column = str(params["y_column"])
    color_by = params.get("color_by")
    size_by = params.get("size_by")
    add_regression = bool(params.get("add_regression", False))
    output_path = params.get("output_path")

    df = _require_df(registry, name)
    for col in [x_column, y_column]:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found")

    plot_df = df[[x_column, y_column] + ([color_by] if color_by else []) + ([size_by] if size_by else [])].dropna()
    if len(plot_df) == 0:
        raise ValueError("No data to plot after dropping missing values")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(
        data=plot_df,
        x=x_column,
        y=y_column,
        hue=color_by,
        size=size_by,
        ax=ax,
    )
    if add_regression:
        sns.regplot(data=plot_df, x=x_column, y=y_column, scatter=False, ax=ax, color="black")

    plot_path, plot_base64 = save_figure(fig, output_path=output_path, filename_prefix="scatter")
    plt.close(fig)

    r, p = stats.pearsonr(plot_df[x_column].astype(float), plot_df[y_column].astype(float))
    slope, intercept, r_value, p_value, _ = stats.linregress(
        plot_df[x_column].astype(float), plot_df[y_column].astype(float)
    )

    return {
        "plot_path": plot_path,
        "plot_base64": plot_base64,
        "correlation": float(r),
        "regression": {
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_value**2),
        },
    }


def plot_correlation_heatmap(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    name = str(params["name"])
    columns = params.get("columns")
    method = str(params.get("method", "pearson"))
    annotate = bool(params.get("annotate", True))
    cmap = str(params.get("cmap", "RdBu_r"))
    output_path = params.get("output_path")

    df = _require_df(registry, name)
    num_cols = _numeric_cols(df, columns)
    if len(num_cols) < 2:
        raise ValueError("Need at least 2 numeric columns for correlation heatmap")

    corr = df[num_cols].corr(method=method)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=annotate, cmap=cmap, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Heatmap")

    plot_path, plot_base64 = save_figure(fig, output_path=output_path, filename_prefix="corr_heatmap")
    plt.close(fig)

    interpretation = "The heatmap visualizes pairwise correlations among numeric columns."
    return {"plot_path": plot_path, "plot_base64": plot_base64, "interpretation": interpretation}


def plot_time_series(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name = str(params["name"])
    date_column = params.get("date_column")
    value_columns = params.get("value_columns")
    secondary_y = params.get("secondary_y") or []
    highlight_periods = params.get("highlight_periods") or []
    add_trend = bool(params.get("add_trend", False))
    output_path = params.get("output_path")

    df = _require_df(registry, name)
    if not isinstance(value_columns, list) or len(value_columns) == 0:
        raise ValueError("value_columns must be a non-empty list")

    for col in value_columns:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found")

    if date_column:
        if date_column not in df.columns:
            raise KeyError(f"date_column '{date_column}' not found")
        x = pd.to_datetime(df[date_column])
    else:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("No date_column provided and DataFrame index is not DatetimeIndex")
        x = df.index

    fig, ax = plt.subplots(figsize=(10, 4))
    for col in value_columns:
        ax.plot(x, df[col], label=col)

    if secondary_y:
        ax2 = ax.twinx()
        for col in secondary_y:
            if col not in df.columns:
                raise KeyError(f"Secondary y column '{col}' not found")
            ax2.plot(x, df[col], label=col, linestyle="--")

    for hp in highlight_periods:
        if not isinstance(hp, dict):
            continue
        start = hp.get("start")
        end = hp.get("end")
        color = hp.get("color", "yellow")
        if start and end:
            ax.axvspan(pd.to_datetime(start), pd.to_datetime(end), color=color, alpha=0.2)

    if add_trend and len(value_columns) == 1:
        y = df[value_columns[0]].astype(float).values
        idx = np.arange(len(y))
        mask = ~np.isnan(y)
        if mask.sum() > 2:
            slope, intercept = np.polyfit(idx[mask], y[mask], 1)
            ax.plot(x, slope * idx + intercept, label="trend", linewidth=2)

    ax.set_title("Time Series")
    ax.legend(loc="best")

    plot_path, plot_base64 = save_figure(fig, output_path=output_path, filename_prefix="timeseries")
    plt.close(fig)

    observations: List[str] = []
    return {"plot_path": plot_path, "plot_base64": plot_base64, "observations": observations}


def profile_dataset(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    minimal = bool(params.get("minimal", False))
    output_format = str(params.get("output_format", "json"))

    if output_format != "json":
        raise ValueError("Only json output_format is supported in this iteration")

    df = _require_df(registry, name)

    missing_cells = int(df.isnull().sum().sum())
    missing_pct = float(missing_cells) / (df.shape[0] * df.shape[1]) * 100 if df.shape[0] * df.shape[1] > 0 else 0.0
    duplicate_rows = int(df.duplicated().sum())
    memory_mb = float(df.memory_usage(deep=True).sum()) / (1024 * 1024)

    overview = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": missing_cells,
        "missing_pct": round(missing_pct, 4),
        "duplicate_rows": duplicate_rows,
        "memory_mb": round(memory_mb, 4),
    }

    if minimal:
        return {"overview": overview, "column_profiles": [], "warnings": [], "recommendations": []}

    column_profiles: List[Dict[str, Any]] = []
    warnings: List[str] = []
    recommendations: List[str] = []

    for col in df.columns:
        s = df[col]
        profile: Dict[str, Any] = {
            "name": str(col),
            "dtype": str(s.dtype),
            "missing": int(s.isnull().sum()),
            "unique": int(s.nunique(dropna=False)),
        }
        if pd.api.types.is_numeric_dtype(s):
            profile.update(
                {
                    "mean": float(s.dropna().astype(float).mean()) if len(s.dropna()) else None,
                    "std": float(s.dropna().astype(float).std()) if len(s.dropna()) else None,
                }
            )
        column_profiles.append(profile)

        if profile["unique"] == int(df.shape[0]):
            warnings.append(f"Column '{col}' has high cardinality (unique for every row) - may be identifier")
            recommendations.append(f"Consider removing '{col}' column before modeling")

    return {"overview": overview, "column_profiles": column_profiles, "warnings": warnings, "recommendations": recommendations}

