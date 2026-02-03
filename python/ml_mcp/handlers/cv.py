"""
Time-series cross-validation helpers (purging + embargo) and evaluation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from ..registry import DataFrameRegistry


def _as_indices(x: np.ndarray) -> List[int]:
    return x.astype(int).tolist()


def _purge_embargo_mask(n: int, test_start: int, test_end: int, purge_window: int, embargo: int) -> np.ndarray:
    mask = np.ones(n, dtype=bool)
    # Remove test region from training.
    mask[test_start:test_end] = False
    # Purge around test region (both sides).
    purge_left = max(0, test_start - purge_window)
    purge_right = min(n, test_end + purge_window)
    mask[purge_left:purge_right] = False
    # Embargo after test.
    if embargo > 0:
        emb_start = test_end
        emb_end = min(n, test_end + embargo)
        mask[emb_start:emb_end] = False
    return mask


def _create_splits_for_n(
    n: int,
    n_splits: int,
    method: str,
    purge_window: int,
    embargo_pct: float,
    test_size: float,
) -> Tuple[List[Dict[str, Any]], List[int], Optional[int], Dict[str, Any]]:
    from skfolio.model_selection import CombinatorialPurgedCV

    if n < 30:
        raise ValueError("dataframe must have at least 30 rows for CV splitting")

    embargo = int(np.ceil(embargo_pct * n))
    indices = np.arange(n, dtype=int)

    splits: List[Dict[str, Any]] = []
    effective_train_size: List[int] = []
    n_paths: Optional[int] = None

    if method == "purged_kfold":
        folds = np.array_split(indices, n_splits)
        for fold in folds:
            if len(fold) == 0:
                continue
            test_start = int(fold[0])
            test_end = int(fold[-1]) + 1
            train_mask = _purge_embargo_mask(n, test_start, test_end, purge_window, embargo)
            train_idx = indices[train_mask]
            splits.append({"train_indices": _as_indices(train_idx), "test_indices": _as_indices(fold)})
            effective_train_size.append(int(len(train_idx)))
    elif method == "walk_forward":
        test_len = int(max(1, np.floor(test_size * n)))
        step = int(max(1, np.floor((n - test_len) / n_splits)))
        for i in range(n_splits):
            train_end = min(n - test_len, (i + 1) * step)
            test_start = train_end
            test_end = min(n, test_start + test_len)
            if test_end - test_start < 1 or train_end < 1:
                continue
            train_mask = _purge_embargo_mask(n, test_start, test_end, purge_window, embargo)
            train_mask[test_start:test_end] = False
            train_idx = indices[:train_end][train_mask[:train_end]]
            test_idx = indices[test_start:test_end]
            splits.append({"train_indices": _as_indices(train_idx), "test_indices": _as_indices(test_idx)})
            effective_train_size.append(int(len(train_idx)))
    elif method == "combinatorial_purged":
        if n_splits < 3:
            raise ValueError("combinatorial_purged requires n_splits >= 3")
        n_test_folds = int(max(2, min(n_splits - 1, n_splits // 2)))
        cv = CombinatorialPurgedCV(
            n_folds=n_splits, n_test_folds=n_test_folds, purged_size=purge_window, embargo_size=embargo
        )
        X = np.zeros((n, 1), dtype=float)
        for train_index, tests in cv.split(X):
            splits.append({"train_indices": _as_indices(train_index), "test_indices": [_as_indices(t) for t in tests]})
            effective_train_size.append(int(len(train_index)))
        n_paths = int(getattr(cv, "n_test_paths", 0))
    else:
        raise ValueError("method must be one of: purged_kfold, combinatorial_purged, walk_forward")

    viz = {
        "n_observations": n,
        "method": method,
        "n_splits": int(len(splits)),
        "purge_window": purge_window,
        "embargo": embargo,
    }

    return splits, effective_train_size, n_paths, viz


def create_purged_cv_splits(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    dataframe_name = str(params["dataframe_name"])
    n_splits = int(params.get("n_splits", 5))
    method = str(params.get("method", "purged_kfold")).lower()
    purge_window = int(params.get("purge_window", 0))
    embargo_pct = float(params.get("embargo_pct", 0.01))
    test_size = float(params.get("test_size", 0.2))

    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if purge_window < 0:
        raise ValueError("purge_window must be >= 0")
    if embargo_pct < 0:
        raise ValueError("embargo_pct must be >= 0")
    if not (0 < test_size < 1):
        raise ValueError("test_size must be in (0, 1)")

    df = registry.get(dataframe_name)
    n = int(len(df))
    splits, effective_train_size, n_paths, viz = _create_splits_for_n(
        n=n,
        n_splits=n_splits,
        method=method,
        purge_window=purge_window,
        embargo_pct=embargo_pct,
        test_size=test_size,
    )

    return {
        "splits": splits,
        "n_paths": n_paths,
        "effective_train_size": effective_train_size,
        "visualization_data": viz,
    }


def _build_model(model_type: str, model_params: Optional[Dict[str, Any]]):
    mp = model_params or {}
    mt = model_type.lower()
    if mt == "random_forest":
        return RandomForestClassifier(random_state=42, **mp)
    if mt == "ridge":
        return LogisticRegression(penalty="l2", solver="lbfgs", multi_class="auto", max_iter=2000, **mp)
    if mt == "lasso":
        return LogisticRegression(penalty="l1", solver="saga", multi_class="auto", max_iter=4000, **mp)
    if mt in {"xgboost", "lightgbm"}:
        raise ImportError(f"model_type '{model_type}' requires an additional dependency not installed by default.")
    raise ValueError("model_type must be one of: random_forest, xgboost, lightgbm, ridge, lasso")


def evaluate_model_with_purged_cv(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    dataframe_name = str(params["dataframe_name"])
    feature_columns = params["feature_columns"]
    target_column = str(params["target_column"])
    model_type = str(params["model_type"])
    model_params = params.get("model_params")
    cv_method = str(params.get("cv_method", "purged_kfold"))
    n_splits = int(params.get("n_splits", 5))
    scoring = params.get("scoring", ["accuracy", "precision", "recall", "f1"])

    if not isinstance(feature_columns, list) or len(feature_columns) == 0:
        raise ValueError("feature_columns must be a non-empty array")
    if not isinstance(scoring, list) or len(scoring) == 0:
        raise ValueError("scoring must be a non-empty array")

    df = registry.get(dataframe_name)
    cols = [str(c) for c in feature_columns]
    missing = [c for c in cols + [target_column] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    X = df[cols].apply(pd.to_numeric, errors="coerce")
    y = df[target_column]
    aligned = pd.concat([X, y], axis=1, join="inner").dropna()
    if len(aligned) < 50:
        raise ValueError("need at least 50 non-null rows for evaluation")

    Xv = aligned[cols].to_numpy(dtype=float)
    yv = aligned[target_column].to_numpy()

    labels = np.unique(yv)
    # This tool currently evaluates classification models only.
    if labels.dtype.kind in {"f"} and not np.all(np.isclose(labels, np.round(labels))):
        raise ValueError("target_column appears continuous; evaluate_model_with_purged_cv currently supports classification targets only")
    if len(labels) < 2:
        raise ValueError("target_column must contain at least 2 classes")
    if len(labels) > 50:
        raise ValueError("target_column has too many unique values for classification evaluation")

    average_mode = "binary" if len(labels) == 2 else "macro"
    pos_label = None
    if average_mode == "binary":
        # Use the larger label value as the positive class by default.
        try:
            pos_label = sorted(labels.tolist())[-1]
        except Exception:
            pos_label = None

    splits, _, _, _ = _create_splits_for_n(
        n=int(len(aligned)),
        n_splits=n_splits,
        method=cv_method.lower(),
        purge_window=0,
        embargo_pct=0.01,
        test_size=0.2,
    )
    if len(splits) == 0:
        raise ValueError("no CV splits produced")

    supported = {"accuracy", "precision", "recall", "f1"}
    for sname in scoring:
        if str(sname) not in supported:
            raise ValueError(f"unsupported scoring metric: {sname}")

    metric_values: Dict[str, List[float]] = {m: [] for m in scoring}
    train_acc: List[float] = []
    test_acc: List[float] = []
    importances: Dict[str, List[float]] = {c: [] for c in cols}
    per_split: List[Dict[str, Any]] = []

    for split in splits:
        train_idx = np.array(split["train_indices"], dtype=int)
        test_idx_raw = split["test_indices"]
        if isinstance(test_idx_raw, list) and len(test_idx_raw) > 0 and isinstance(test_idx_raw[0], list):
            # combinatorial_purged: evaluate on each test fold and average
            test_sets = [np.array(t, dtype=int) for t in test_idx_raw]
        else:
            test_sets = [np.array(test_idx_raw, dtype=int)]

        model = _build_model(model_type, model_params if isinstance(model_params, dict) else None)
        model.fit(Xv[train_idx], yv[train_idx])

        # Training accuracy for overfit proxy.
        yhat_train = model.predict(Xv[train_idx])
        tr_acc = float(accuracy_score(yv[train_idx], yhat_train))
        train_acc.append(tr_acc)

        split_metrics: Dict[str, float] = {m: 0.0 for m in scoring}
        split_acc = 0.0
        for test_idx in test_sets:
            yhat = model.predict(Xv[test_idx])
            split_acc += float(accuracy_score(yv[test_idx], yhat))
            for m in scoring:
                if m == "accuracy":
                    split_metrics[m] += float(accuracy_score(yv[test_idx], yhat))
                elif m == "precision":
                    split_metrics[m] += float(
                        precision_score(
                            yv[test_idx],
                            yhat,
                            average=average_mode,
                            zero_division=0,
                            **({"pos_label": pos_label} if pos_label is not None and average_mode == "binary" else {}),
                        )
                    )
                elif m == "recall":
                    split_metrics[m] += float(
                        recall_score(
                            yv[test_idx],
                            yhat,
                            average=average_mode,
                            zero_division=0,
                            **({"pos_label": pos_label} if pos_label is not None and average_mode == "binary" else {}),
                        )
                    )
                elif m == "f1":
                    split_metrics[m] += float(
                        f1_score(
                            yv[test_idx],
                            yhat,
                            average=average_mode,
                            zero_division=0,
                            **({"pos_label": pos_label} if pos_label is not None and average_mode == "binary" else {}),
                        )
                    )
        denom = float(len(test_sets))
        for m in scoring:
            split_metrics[m] /= denom
            metric_values[m].append(float(split_metrics[m]))
        split_acc /= denom
        test_acc.append(float(split_acc))

        # Feature importance / coefficients.
        if hasattr(model, "feature_importances_"):
            fi = np.asarray(getattr(model, "feature_importances_"), dtype=float)
        elif hasattr(model, "coef_"):
            fi = np.asarray(getattr(model, "coef_"), dtype=float).reshape(-1)
            fi = np.abs(fi)
        else:
            fi = np.full(len(cols), np.nan, dtype=float)

        for c, v in zip(cols, fi.tolist()):
            importances[c].append(float(v))

        per_split.append(
            {
                "train_size": int(len(train_idx)),
                "test_size": int(sum(len(t) for t in test_sets)),
                "metrics": split_metrics,
                "train_accuracy": tr_acc,
                "test_accuracy": float(split_acc),
            }
        )

    scores_summary: Dict[str, Any] = {}
    for m, vals in metric_values.items():
        arr = np.asarray(vals, dtype=float)
        scores_summary[m] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}

    fi_mean = {c: float(np.nanmean(importances[c])) for c in cols}
    fi_std = {c: float(np.nanstd(importances[c], ddof=1)) if len(importances[c]) > 1 else 0.0 for c in cols}

    gap = float(np.mean(np.asarray(train_acc) - np.asarray(test_acc)))
    prob_overfit = float(np.mean((np.asarray(train_acc) - np.asarray(test_acc)) > 0.05))

    return {
        "scores": scores_summary,
        "score_distributions": metric_values,
        "feature_importances": {"mean": fi_mean, "std": fi_std},
        "overfitting_metrics": {"train_test_gap": gap, "probability_of_overfit": prob_overfit},
        "per_split_results": per_split,
    }

