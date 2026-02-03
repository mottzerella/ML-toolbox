"""
Data preparation handlers.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _resolve_and_validate_path(source: str, allowed_dirs: Optional[List[str]]) -> str:
    p = Path(source).expanduser()
    if not p.is_absolute():
        raise ValueError("source must be an absolute path")

    resolved = p.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: {resolved}")

    if allowed_dirs:
        allowed_resolved = [Path(d).expanduser().resolve() for d in allowed_dirs]
        if not any(str(resolved).startswith(str(ad) + os.sep) or resolved == ad for ad in allowed_resolved):
            raise PermissionError(
                "source path is outside allowed directories. "
                "Configure ALLOWED_DATA_DIRS on the Node side to permit this path."
            )

    return str(resolved)


def _detect_format(path_str: str) -> str:
    suffix = Path(path_str).suffix.lower()
    format_map = {
        ".csv": "csv",
        ".xlsx": "excel",
        ".xls": "excel",
        ".parquet": "parquet",
        ".json": "json",
    }
    return format_map.get(suffix, "csv")


def _numeric_columns(df: pd.DataFrame, columns: Optional[List[str]] = None) -> List[str]:
    cols = columns if columns is not None else df.columns.tolist()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def load_data(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    source = str(params["source"])
    name = str(params["name"])
    file_format = params.get("format")
    parse_dates = params.get("parse_dates")
    index_col = params.get("index_col")
    nrows = params.get("nrows")
    allowed_dirs = params.get("allowed_dirs")

    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")

    resolved_source = _resolve_and_validate_path(source, allowed_dirs)

    if file_format is None:
        file_format = _detect_format(resolved_source)

    read_kwargs: Dict[str, Any] = {}
    if parse_dates:
        read_kwargs["parse_dates"] = parse_dates
    if index_col:
        read_kwargs["index_col"] = index_col
    if nrows is not None:
        read_kwargs["nrows"] = int(nrows)

    if file_format == "csv":
        df = pd.read_csv(resolved_source, **read_kwargs)
    elif file_format == "excel":
        df = pd.read_excel(resolved_source, **read_kwargs)
    elif file_format == "parquet":
        df = pd.read_parquet(resolved_source)
        if parse_dates:
            for col in parse_dates:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col])
        if index_col and index_col in df.columns:
            df = df.set_index(index_col)
    elif file_format == "json":
        df = pd.read_json(resolved_source)
        if parse_dates:
            for col in parse_dates:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col])
        if index_col and index_col in df.columns:
            df = df.set_index(index_col)
    else:
        raise ValueError(f"Unsupported format: {file_format}")

    registry.set(name, df)
    return registry.get_info(name)


def get_data_info(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    df = registry.get(name)

    columns: List[Dict[str, Any]] = []
    for col in df.columns:
        missing = int(df[col].isnull().sum())
        columns.append(
            {
                "name": str(col),
                "dtype": str(df[col].dtype),
                "missing": missing,
                "missing_pct": round((missing / len(df) * 100) if len(df) > 0 else 0.0, 2),
            }
        )

    is_time_series = False
    date_range = None

    if isinstance(df.index, pd.DatetimeIndex):
        is_time_series = True
        date_range = {"start": str(df.index.min()), "end": str(df.index.max())}
    else:
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                is_time_series = True
                date_range = {"start": str(df[col].min()), "end": str(df[col].max())}
                break

    return {
        "name": name,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": columns,
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4),
        "index_type": type(df.index).__name__,
        "is_time_series": is_time_series,
        "date_range": date_range,
    }


def clean_missing_values(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    strategy = str(params["strategy"])
    columns = params.get("columns")
    fill_value = params.get("fill_value")
    threshold = params.get("threshold")

    df = registry.get(name).copy()
    rows_before = int(len(df))

    if columns is None:
        columns = df.columns.tolist()
    if not isinstance(columns, list) or not columns:
        raise ValueError("columns must be a non-empty list or omitted")

    missing_cols = [c for c in columns if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Columns not found: {missing_cols}")

    columns_affected: List[str] = []

    if strategy == "drop_rows":
        before_missing = int(df[columns].isnull().any(axis=1).sum())
        df = df.dropna(subset=columns)
        rows_after = int(len(df))
        columns_affected = [c for c in columns if before_missing > 0 and df[c].isnull().any()]
        rows_affected = rows_before - rows_after
    elif strategy == "drop_cols":
        if threshold is None:
            raise ValueError("threshold is required for drop_cols")
        pct = df[columns].isnull().sum() / len(df) * 100 if len(df) > 0 else 0
        cols_to_drop = pct[pct > float(threshold)].index.tolist()
        df = df.drop(columns=cols_to_drop)
        columns_affected = [str(c) for c in cols_to_drop]
        rows_affected = 0
    elif strategy == "fill_mean":
        for col in _numeric_columns(df, columns):
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mean())
                columns_affected.append(col)
        rows_affected = 0
    elif strategy == "fill_median":
        for col in _numeric_columns(df, columns):
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())
                columns_affected.append(col)
        rows_affected = 0
    elif strategy == "fill_mode":
        for col in columns:
            if df[col].isnull().any():
                mode = df[col].mode()
                if len(mode) == 0:
                    raise ValueError(f"Cannot fill_mode for column '{col}' (no mode available)")
                df[col] = df[col].fillna(mode.iloc[0])
                columns_affected.append(col)
        rows_affected = 0
    elif strategy == "fill_value":
        for col in columns:
            if df[col].isnull().any():
                df[col] = df[col].fillna(fill_value)
                columns_affected.append(col)
        rows_affected = 0
    elif strategy == "fill_forward":
        before = df[columns].isnull().any()
        df[columns] = df[columns].ffill()
        columns_affected = [c for c in columns if before[c]]
        rows_affected = 0
    elif strategy == "fill_backward":
        before = df[columns].isnull().any()
        df[columns] = df[columns].bfill()
        columns_affected = [c for c in columns if before[c]]
        rows_affected = 0
    elif strategy == "interpolate":
        for col in _numeric_columns(df, columns):
            if df[col].isnull().any():
                df[col] = df[col].interpolate()
                columns_affected.append(col)
        rows_affected = 0
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    registry.set(name, df)

    return {
        "rows_before": rows_before,
        "rows_after": int(len(df)),
        "rows_affected": int(rows_affected),
        "columns_affected": columns_affected,
        "strategy_applied": strategy,
    }


def handle_outliers(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    method = str(params["method"])
    action = str(params.get("action", "detect_only"))
    threshold = params.get("threshold")
    columns = params.get("columns")

    df = registry.get(name).copy()

    if columns is None:
        columns = _numeric_columns(df)
    else:
        columns = _numeric_columns(df, columns)

    if not columns:
        raise ValueError("No numeric columns available for outlier handling")

    if method == "zscore":
        thresh = float(threshold) if threshold is not None else 3.0
        def is_outlier(s: pd.Series) -> pd.Series:
            std = float(s.std(ddof=0))
            if std == 0.0 or np.isnan(std):
                return pd.Series([False] * len(s), index=s.index)
            z = (s - s.mean()) / std
            return z.abs() > thresh
    elif method == "iqr":
        k = float(threshold) if threshold is not None else 1.5
        def is_outlier(s: pd.Series) -> pd.Series:
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - k * iqr
            upper = q3 + k * iqr
            return (s < lower) | (s > upper)
    elif method == "mad":
        thresh = float(threshold) if threshold is not None else 3.5
        def is_outlier(s: pd.Series) -> pd.Series:
            med = s.median()
            mad = (s - med).abs().median()
            if mad == 0.0 or np.isnan(float(mad)):
                return pd.Series([False] * len(s), index=s.index)
            modified_z = 0.6745 * (s - med) / mad
            return modified_z.abs() > thresh
    else:
        raise ValueError(f"Unknown method: {method}")

    outliers_detected: Dict[str, Any] = {}
    overall_mask = pd.Series([False] * len(df), index=df.index)

    sample_limit = 200

    for col in columns:
        mask = is_outlier(df[col].astype(float))
        overall_mask = overall_mask | mask
        idx = df.index[mask].tolist()
        vals = df.loc[mask, col].tolist()

        truncated = len(idx) > sample_limit
        outliers_detected[col] = {
            "count": int(mask.sum()),
            "indices": idx[:sample_limit],
            "values": vals[:sample_limit],
            "truncated": truncated,
        }

        if action == "clip":
            # Clip to bounds used by the method
            if method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                k = float(threshold) if threshold is not None else 1.5
                lower = q1 - k * iqr
                upper = q3 + k * iqr
                df[col] = df[col].clip(lower=lower, upper=upper)
            else:
                # For zscore/mad, clip to percentile bounds as a deterministic proxy
                lower = df[col].quantile(0.01)
                upper = df[col].quantile(0.99)
                df[col] = df[col].clip(lower=lower, upper=upper)
        elif action == "replace_median":
            med = df[col].median()
            df.loc[mask, col] = med

    rows_affected = int(overall_mask.sum())

    if action == "remove":
        df = df.loc[~overall_mask].copy()
    elif action not in ("detect_only", "clip", "replace_median"):
        raise ValueError(f"Unknown action: {action}")

    registry.set(name, df)

    return {
        "outliers_detected": outliers_detected,
        "action_taken": action,
        "rows_affected": rows_affected,
    }


def transform_columns(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    transformations = params["transformations"]

    if not isinstance(transformations, list) or len(transformations) == 0:
        raise ValueError("transformations must be a non-empty list")

    df = registry.get(name).copy()

    new_columns: List[str] = []
    columns_modified: List[str] = []

    for t in transformations:
        if not isinstance(t, dict):
            raise ValueError("Each transformation must be an object")

        column = t.get("column")
        operation = t.get("operation")
        new_column = t.get("new_column") or column

        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found")

        if operation in ("standardize", "normalize", "log", "log1p"):
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise ValueError(f"Column '{column}' must be numeric for operation '{operation}'")

        if operation == "standardize":
            s = df[column].astype(float)
            std = float(s.std(ddof=0))
            if std == 0.0 or np.isnan(std):
                raise ValueError(f"Cannot standardize column '{column}' (std=0)")
            df[new_column] = (s - float(s.mean())) / std
        elif operation == "normalize":
            s = df[column].astype(float)
            mn = float(s.min())
            mx = float(s.max())
            if mx == mn:
                raise ValueError(f"Cannot normalize column '{column}' (min=max)")
            df[new_column] = (s - mn) / (mx - mn)
        elif operation == "log":
            s = df[column].astype(float)
            if (s <= 0).any():
                raise ValueError(f"Cannot log-transform column '{column}' with non-positive values")
            df[new_column] = np.log(s)
        elif operation == "log1p":
            s = df[column].astype(float)
            if (s < -1).any():
                raise ValueError(f"Cannot log1p-transform column '{column}' with values < -1")
            df[new_column] = np.log1p(s)
        elif operation == "to_datetime":
            df[new_column] = pd.to_datetime(df[column])
        elif operation == "to_category":
            df[new_column] = df[column].astype("category")
        elif operation == "one_hot":
            prefix = str(t.get("new_column") or column)
            dummies = pd.get_dummies(df[column], prefix=prefix)
            df = df.drop(columns=[column])
            df = pd.concat([df, dummies], axis=1)
            new_columns.extend([str(c) for c in dummies.columns.tolist()])
            columns_modified.append(str(column))
            continue
        else:
            raise ValueError(f"Unknown operation: {operation}")

        if new_column not in df.columns:
            raise ValueError("Internal error: transformation did not create target column")
        if new_column != column:
            new_columns.append(str(new_column))
        columns_modified.append(str(column))

    registry.set(name, df)

    return {
        "transformations_applied": int(len(transformations)),
        "new_columns": list(dict.fromkeys(new_columns)),
        "columns_modified": list(dict.fromkeys(columns_modified)),
    }


def compute_returns(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    price_column = str(params["price_column"])
    return_type = str(params.get("return_type", "simple"))
    periods = int(params.get("periods", 1))
    result_column = str(params.get("result_column", f"{price_column}_return"))

    df = registry.get(name).copy()

    if price_column not in df.columns:
        raise KeyError(f"Column '{price_column}' not found in DataFrame")

    prices = df[price_column].astype(float)

    if return_type == "simple":
        returns = prices.pct_change(periods=periods)
    elif return_type == "log":
        returns = np.log(prices / prices.shift(periods))
    else:
        raise ValueError(f"Unknown return_type: {return_type}")

    df[result_column] = returns
    registry.set(name, df)

    valid_returns = returns.dropna()
    if len(valid_returns) == 0:
        raise ValueError("No valid returns produced (insufficient data)")

    from scipy import stats

    return {
        "result_column": result_column,
        "return_type": return_type,
        "periods": periods,
        "stats": {
            "mean": float(valid_returns.mean()),
            "std": float(valid_returns.std()),
            "min": float(valid_returns.min()),
            "max": float(valid_returns.max()),
            "skewness": float(stats.skew(valid_returns)),
            "kurtosis": float(stats.kurtosis(valid_returns)),
        },
    }


def compute_rolling_stats(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    column = str(params["column"])
    window = int(params["window"])
    statistics = params["statistics"]
    min_periods = params.get("min_periods")

    if window <= 0:
        raise ValueError("window must be > 0")
    if not isinstance(statistics, list) or len(statistics) == 0:
        raise ValueError("statistics must be a non-empty list")

    df = registry.get(name).copy()
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found")

    mp = int(min_periods) if min_periods is not None else window
    roll = df[column].astype(float).rolling(window=window, min_periods=mp)

    stat_map = {
        "mean": roll.mean,
        "std": roll.std,
        "min": roll.min,
        "max": roll.max,
        "sum": roll.sum,
        "var": roll.var,
        "skew": roll.skew,
        "kurt": roll.kurt,
    }

    created: List[str] = []
    for stat in statistics:
        stat = str(stat)
        if stat not in stat_map:
            raise ValueError(f"Unknown statistic: {stat}")
        new_col = f"{column}_rolling_{stat}_{window}"
        df[new_col] = stat_map[stat]()
        created.append(new_col)

    registry.set(name, df)

    null_rows_created = int(max(0, mp - 1))
    return {"columns_created": created, "window": window, "null_rows_created": null_rows_created}


def _coerce_condition_value_for_comparison(col: str, series: pd.Series, op: str, val: Any) -> Any:
    """
    Coerce incoming condition values for comparison operators.

    Claude Code / MCP clients sometimes send numbers as JSON strings (e.g. "0").
    For numeric comparisons, Pandas rejects comparing float dtype to str dtype.
    """
    if op not in (">", ">=", "<", "<="):
        return val

    if pd.api.types.is_numeric_dtype(series):
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
            return float(val)
        if isinstance(val, str):
            s = val.strip()
            try:
                return float(s)
            except ValueError as e:
                raise TypeError(
                    f"Condition value for column '{col}' must be numeric for operator '{op}'. Got {val!r}."
                ) from e
        raise TypeError(
            f"Condition value for column '{col}' must be numeric for operator '{op}'. Got type {type(val).__name__}."
        )

    if pd.api.types.is_datetime64_any_dtype(series):
        if isinstance(val, str):
            return pd.to_datetime(val)
        raise TypeError(
            f"Condition value for column '{col}' must be a datetime string for operator '{op}'. Got type {type(val).__name__}."
        )

    return val


def filter_data(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    conditions = params.get("conditions") or []
    date_range = params.get("date_range")
    rows = params.get("rows")
    columns = params.get("columns")
    save_as = params.get("save_as")

    df = registry.get(name).copy()
    rows_before = int(len(df))
    conditions_applied = 0

    if date_range is not None:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("date_range filtering requires a DatetimeIndex (use load_data index_col or transform_columns)")
        start = date_range.get("start")
        end = date_range.get("end")
        if start:
            df = df.loc[df.index >= pd.to_datetime(start)]
        if end:
            df = df.loc[df.index <= pd.to_datetime(end)]

    if conditions:
        if not isinstance(conditions, list):
            raise ValueError("conditions must be a list")
        for cond in conditions:
            if not isinstance(cond, dict):
                raise ValueError("Each condition must be an object")
            col = cond.get("column")
            op = cond.get("operator")
            val = cond.get("value")
            if col not in df.columns:
                raise KeyError(f"Column '{col}' not found")
            series = df[col]
            val = _coerce_condition_value_for_comparison(str(col), series, str(op), val)

            if op == "==":
                df = df[series == val]
            elif op == "!=":
                df = df[series != val]
            elif op == ">":
                df = df[series > val]
            elif op == ">=":
                df = df[series >= val]
            elif op == "<":
                df = df[series < val]
            elif op == "<=":
                df = df[series <= val]
            elif op == "in":
                if not isinstance(val, list):
                    raise ValueError("value must be a list for 'in' operator")
                df = df[series.isin(val)]
            elif op == "not_in":
                if not isinstance(val, list):
                    raise ValueError("value must be a list for 'not_in' operator")
                df = df[~series.isin(val)]
            elif op == "contains":
                df = df[series.astype(str).str.contains(str(val), na=False)]
            elif op == "startswith":
                df = df[series.astype(str).str.startswith(str(val), na=False)]
            elif op == "endswith":
                df = df[series.astype(str).str.endswith(str(val), na=False)]
            else:
                raise ValueError(f"Unknown operator: {op}")
            conditions_applied += 1

    if rows is not None:
        if "head" in rows:
            df = df.head(int(rows["head"]))
        elif "tail" in rows:
            df = df.tail(int(rows["tail"]))
        else:
            start = int(rows.get("start", 0))
            end = rows.get("end")
            if end is None:
                df = df.iloc[start:]
            else:
                df = df.iloc[start:int(end)]

    if columns is not None:
        if not isinstance(columns, list) or len(columns) == 0:
            raise ValueError("columns must be a non-empty list")
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        df = df[columns]

    if save_as:
        registry.set(str(save_as), df)
    else:
        registry.set(name, df)

    return {
        "rows_before": rows_before,
        "rows_after": int(len(df)),
        "conditions_applied": int(conditions_applied),
        "saved_as": str(save_as) if save_as else None,
    }

