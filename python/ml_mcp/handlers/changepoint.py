"""
Change-point detection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _get_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) < 20:
        raise ValueError("series must contain at least 20 non-null numeric values")
    return s


def _penalty_value(penalty: str, x: np.ndarray, manual_penalty: Optional[float]) -> float:
    pen = penalty.lower()
    if pen == "manual":
        if manual_penalty is None:
            raise ValueError("manual_penalty is required when penalty='manual'")
        return float(manual_penalty)
    # Heuristic penalties for univariate series.
    n = max(1, len(x))
    scale = float(np.var(x)) if np.isfinite(np.var(x)) and np.var(x) > 0 else 1.0
    if pen == "bic":
        return float(np.log(n) * scale)
    if pen == "aic":
        return float(2.0 * scale)
    raise ValueError("penalty must be one of: bic, aic, manual")


def detect_change_points(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import ruptures as rpt

    dataframe_name = str(params["dataframe_name"])
    column = str(params["column"])
    method = str(params.get("method", "pelt")).lower()
    cost_function = str(params.get("cost_function", "rbf"))
    penalty = str(params.get("penalty", "bic"))
    manual_penalty = params.get("manual_penalty")
    min_segment_length = int(params.get("min_segment_length", 5))
    n_change_points = params.get("n_change_points")

    if min_segment_length < 2:
        raise ValueError("min_segment_length must be >= 2")

    df = registry.get(dataframe_name)
    s = _get_series(df, column)
    x = s.to_numpy(dtype=float).reshape(-1, 1)
    n = int(len(x))

    algo: Any
    if method == "pelt":
        algo = rpt.Pelt(model=cost_function, min_size=min_segment_length)
    elif method == "binseg":
        algo = rpt.Binseg(model=cost_function, min_size=min_segment_length)
    elif method == "bottomup":
        algo = rpt.BottomUp(model=cost_function, min_size=min_segment_length)
    elif method == "window":
        algo = rpt.Window(width=max(min_segment_length, 5), model=cost_function)
    else:
        raise ValueError("method must be one of: pelt, binseg, bottomup, window")

    algo = algo.fit(x)

    cps: List[int]
    if n_change_points is not None:
        cps = algo.predict(n_bkps=int(n_change_points) + 1)
    else:
        penv = _penalty_value(penalty, x.squeeze(), float(manual_penalty) if manual_penalty is not None else None)
        cps = algo.predict(pen=penv)

    # ruptures includes final endpoint n; return only internal change points.
    cps_internal = [int(cp) for cp in cps if int(cp) < n]

    dates: List[str] = []
    if isinstance(s.index, pd.DatetimeIndex):
        for cp in cps_internal:
            dates.append(str(s.index[cp - 1]))

    bounds = [0] + cps_internal + [n]
    seg_stats: List[Dict[str, Any]] = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        seg = x[a:b, 0]
        seg_stats.append(
            {
                "start_index": int(a),
                "end_index": int(b),
                "mean": float(np.mean(seg)) if len(seg) else float("nan"),
                "std": float(np.std(seg, ddof=1)) if len(seg) > 1 else float("nan"),
                "duration": int(b - a),
            }
        )

    return {
        "change_points": cps_internal,
        "change_point_dates": dates,
        "n_segments": int(len(bounds) - 1),
        "segment_statistics": seg_stats,
        "confidence": [None for _ in cps_internal],
    }

