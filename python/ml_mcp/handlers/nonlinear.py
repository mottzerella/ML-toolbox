"""
Non-linear dependency measures (distance correlation, mutual information, MIC).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from ..registry import DataFrameRegistry


def _numeric_df(df: pd.DataFrame, columns: Optional[List[str]]) -> pd.DataFrame:
    if columns is None:
        view = df.select_dtypes(include=[np.number]).copy()
        if view.shape[1] < 2:
            raise ValueError("dataframe must contain at least 2 numeric columns")
        return view.dropna()
    cols = [str(c) for c in columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    view = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if view.shape[1] < 2:
        raise ValueError("need at least 2 columns")
    if len(view) < 20:
        raise ValueError("need at least 20 aligned non-null rows")
    return view


def _pairwise_indices(n: int) -> List[Tuple[int, int]]:
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            out.append((i, j))
    return out


def compute_nonlinear_dependencies(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import dcor

    dataframe_name = str(params["dataframe_name"])
    columns = params.get("columns")
    measures = params.get("measures", ["distance_correlation", "mutual_information"])
    test_independence = bool(params.get("test_independence", True))
    n_permutations = int(params.get("n_permutations", 500))

    if not isinstance(measures, list) or len(measures) == 0:
        raise ValueError("measures must be a non-empty array")
    measures_set = {str(m) for m in measures}
    if n_permutations <= 0:
        raise ValueError("n_permutations must be > 0")

    df = registry.get(dataframe_name)
    view = _numeric_df(df, columns if isinstance(columns, list) else None)
    cols = list(view.columns.astype(str))
    X = view.to_numpy(dtype=float)
    n = X.shape[1]

    dcor_mat = np.full((n, n), np.nan, dtype=float)
    mi_mat = np.full((n, n), np.nan, dtype=float)
    mic_mat = np.full((n, n), np.nan, dtype=float)
    pvals = np.full((n, n), np.nan, dtype=float)

    pairs = _pairwise_indices(n)

    if "distance_correlation" in measures_set:
        for i, j in pairs:
            v = float(dcor.distance_correlation(X[:, i], X[:, j]))
            dcor_mat[i, j] = v
            dcor_mat[j, i] = v
        np.fill_diagonal(dcor_mat, 1.0)

    if "mutual_information" in measures_set:
        for j in range(n):
            y = X[:, j]
            for i in range(n):
                if i == j:
                    mi_mat[i, j] = 0.0
                    continue
                mi = mutual_info_regression(X[:, [i]], y, random_state=42)
                mi_mat[i, j] = float(mi[0])
        # Symmetrize for reporting.
        mi_mat = 0.5 * (mi_mat + mi_mat.T)

    if "mic" in measures_set:
        try:
            from minepy import MINE
        except Exception as e:
            raise ImportError(
                "minepy is required for measures including 'mic'. Install with: python -m pip install -e \".[mic]\""
            ) from e
        mine = MINE(alpha=0.6, c=15)
        for i, j in pairs:
            mine.compute_score(X[:, i], X[:, j])
            v = float(mine.mic())
            mic_mat[i, j] = v
            mic_mat[j, i] = v
        np.fill_diagonal(mic_mat, 1.0)

    if test_independence and "distance_correlation" in measures_set:
        rng = np.random.default_rng(42)
        for i, j in pairs:
            obs = float(dcor_mat[i, j])
            if not np.isfinite(obs):
                continue
            count = 0
            y = X[:, j].copy()
            for _ in range(n_permutations):
                rng.shuffle(y)
                v = float(dcor.distance_correlation(X[:, i], y))
                if v >= obs:
                    count += 1
            p = (count + 1) / (n_permutations + 1)
            pvals[i, j] = p
            pvals[j, i] = p
        np.fill_diagonal(pvals, 0.0)

    pearson = np.corrcoef(X, rowvar=False)
    nonlinear_pairs: List[Dict[str, Any]] = []
    if "distance_correlation" in measures_set:
        for i, j in pairs:
            dc = float(dcor_mat[i, j])
            pc = float(pearson[i, j])
            if np.isfinite(dc) and np.isfinite(pc) and (dc - abs(pc)) > 0.3 and dc > 0.3:
                nonlinear_pairs.append(
                    {
                        "x": cols[i],
                        "y": cols[j],
                        "distance_correlation": dc,
                        "pearson_correlation": pc,
                        "delta": float(dc - abs(pc)),
                    }
                )

    interp_parts = []
    if nonlinear_pairs:
        top = sorted(nonlinear_pairs, key=lambda d: d["delta"], reverse=True)[:5]
        interp_parts.append("Non-linear relationships detected beyond Pearson correlation.")
        interp_parts.append("Top pairs: " + ", ".join(f"{d['x']}~{d['y']}" for d in top) + ".")
    else:
        interp_parts.append("No strong non-linear relationships detected beyond Pearson correlation thresholds used.")

    out: Dict[str, Any] = {
        "distance_correlation_matrix": dcor_mat.astype(float).tolist() if "distance_correlation" in measures_set else None,
        "mutual_information_matrix": mi_mat.astype(float).tolist() if "mutual_information" in measures_set else None,
        "independence_tests": {"p_values": pvals.astype(float).tolist(), "columns": cols} if test_independence else None,
        "pearson_comparison": {"pairs": nonlinear_pairs, "columns": cols},
        "interpretation": " ".join(interp_parts),
    }

    if "mic" in measures_set:
        out["mic_matrix"] = mic_mat.astype(float).tolist()

    return out

