"""
Regime detection and regime-switching models.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _get_matrix(df: pd.DataFrame, columns: List[str]) -> np.ndarray:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    x = df[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(x) < 30:
        raise ValueError("inputs must have at least 30 aligned non-null rows")
    return x.to_numpy(dtype=float)


def _stationary_distribution(P: np.ndarray) -> List[float]:
    # Solve pi = pi P (left eigenvector with eigenvalue 1).
    w, v = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(w - 1.0)))
    vec = np.real(v[:, idx])
    vec = np.maximum(vec, 0.0)
    s = float(np.sum(vec))
    if s == 0:
        vec = np.ones(P.shape[0], dtype=float) / P.shape[0]
    else:
        vec = vec / s
    return vec.astype(float).tolist()


def _hmm_aic_bic(loglik: float, n_params: int, n_obs: int) -> Tuple[float, float]:
    aic = 2 * n_params - 2 * loglik
    bic = np.log(max(1, n_obs)) * n_params - 2 * loglik
    return float(aic), float(bic)


def _hmm_num_params(n_states: int, n_features: int, covariance_type: str) -> int:
    # Rough parameter count for GaussianHMM.
    trans = n_states * (n_states - 1)
    start = n_states - 1
    means = n_states * n_features
    if covariance_type == "full":
        cov = n_states * (n_features * (n_features + 1) // 2)
    elif covariance_type == "diag":
        cov = n_states * n_features
    elif covariance_type == "tied":
        cov = (n_features * (n_features + 1) // 2)
    elif covariance_type == "spherical":
        cov = n_states
    else:
        cov = n_states * n_features
    return int(trans + start + means + cov)


def fit_hidden_markov_model(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from hmmlearn.hmm import GaussianHMM

    dataframe_name = str(params["dataframe_name"])
    columns = params["columns"]
    n_states = int(params.get("n_states", 2))
    covariance_type = str(params.get("covariance_type", "full"))
    n_iter = int(params.get("n_iter", 100))
    select_states = bool(params.get("select_states", False))

    if not isinstance(columns, list) or len(columns) == 0:
        raise ValueError("columns must be a non-empty array")
    if n_states < 2 or n_states > 10:
        raise ValueError("n_states must be between 2 and 10")
    if n_iter <= 0:
        raise ValueError("n_iter must be > 0")

    df = registry.get(dataframe_name)
    X = _get_matrix(df, [str(c) for c in columns])
    n_obs, n_features = X.shape

    def _fit(k: int) -> Tuple[GaussianHMM, float, float, float]:
        model = GaussianHMM(n_components=k, covariance_type=covariance_type, n_iter=n_iter, random_state=42)
        model.fit(X)
        ll = float(model.score(X))
        k_params = _hmm_num_params(k, n_features, covariance_type)
        aic, bic = _hmm_aic_bic(ll, k_params, n_obs)
        return model, ll, aic, bic

    best_model: Optional[GaussianHMM] = None
    best_ll = float("nan")
    best_aic = float("nan")
    best_bic = float("nan")

    if select_states:
        best_bic_val = float("inf")
        for k in range(2, min(4, n_states) + 1) if n_states > 2 else [2, 3, 4]:
            try:
                m, ll, aic, bic = _fit(int(k))
            except Exception:
                continue
            if bic < best_bic_val:
                best_bic_val = bic
                best_model, best_ll, best_aic, best_bic = m, ll, aic, bic
        if best_model is None:
            best_model, best_ll, best_aic, best_bic = _fit(n_states)
    else:
        best_model, best_ll, best_aic, best_bic = _fit(n_states)

    assert best_model is not None
    k = int(best_model.n_components)

    trans = np.asarray(best_model.transmat_, dtype=float)
    means = np.asarray(best_model.means_, dtype=float)
    covars = np.asarray(best_model.covars_, dtype=float)
    stationary = _stationary_distribution(trans)

    states = best_model.predict(X).astype(int).tolist()
    probs = best_model.predict_proba(X).astype(float).tolist()
    current_state = int(states[-1])

    # Interpretation: label states by first feature mean.
    order = np.argsort(means[:, 0])
    labels = {}
    for rank, idx in enumerate(order.tolist()):
        if rank == 0:
            labels[str(idx)] = "low"
        elif rank == len(order) - 1:
            labels[str(idx)] = "high"
        else:
            labels[str(idx)] = "mid"

    return {
        "n_states": k,
        "state_means": means.astype(float).tolist(),
        "state_covariances": covars.astype(float).tolist(),
        "transition_matrix": trans.tolist(),
        "stationary_distribution": stationary,
        "state_sequence": states,
        "state_probabilities": probs,
        "current_state": current_state,
        "model_selection": {"aic": best_aic, "bic": best_bic},
        "interpretation": {"state_labels": labels, "ordered_by_first_feature_mean": order.astype(int).tolist()},
    }


def fit_markov_switching_regression(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    import statsmodels.api as sm
    from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    dataframe_name = str(params["dataframe_name"])
    dependent_column = str(params["dependent_column"])
    independent_columns = params.get("independent_columns", [])
    n_regimes = int(params.get("n_regimes", 2))
    switching_variance = bool(params.get("switching_variance", True))
    ar_order = int(params.get("ar_order", 0))

    if n_regimes < 2:
        raise ValueError("n_regimes must be >= 2")
    if ar_order < 0:
        raise ValueError("ar_order must be >= 0")
    if not isinstance(independent_columns, list):
        raise ValueError("independent_columns must be an array")

    df = registry.get(dataframe_name)
    if dependent_column not in df.columns:
        raise KeyError(f"Column not found: {dependent_column}")

    y = pd.to_numeric(df[dependent_column], errors="coerce")

    if len(independent_columns) > 0:
        missing = [c for c in independent_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        X = df[[str(c) for c in independent_columns]].apply(pd.to_numeric, errors="coerce")
        aligned = pd.concat([y, X], axis=1, join="inner").dropna()
        y_al = aligned.iloc[:, 0]
        X_al = aligned.iloc[:, 1:]
        X_al = sm.add_constant(X_al, has_constant="add")
        model = MarkovRegression(
            y_al,
            k_regimes=n_regimes,
            exog=X_al,
            switching_variance=switching_variance,
        )
    else:
        aligned = y.dropna()
        if ar_order > 0:
            model = MarkovAutoregression(
                aligned,
                k_regimes=n_regimes,
                order=ar_order,
                switching_variance=switching_variance,
            )
        else:
            model = MarkovRegression(
                aligned,
                k_regimes=n_regimes,
                trend="c",
                switching_variance=switching_variance,
            )

    res = model.fit(disp=False)

    # Transition matrix (constant). statsmodels stores as (k, k, 1) or similar.
    trans = np.asarray(getattr(res, "regime_transition", None))
    if trans.ndim == 3:
        trans_mat = trans[:, :, 0]
    else:
        trans_mat = trans

    # Expected duration in each regime: 1 / (1 - p_ii)
    diag = np.diag(trans_mat).astype(float)
    expected_durations = (1.0 / np.maximum(1e-12, 1.0 - diag)).tolist()

    smoothed = np.asarray(res.smoothed_marginal_probabilities).T.astype(float).tolist()

    # Provide per-regime parameter dicts based on names.
    names = list(getattr(model, "param_names", []))
    pvec = np.asarray(res.params, dtype=float)
    per_regime: List[Dict[str, float]] = [dict() for _ in range(n_regimes)]
    common: Dict[str, float] = {}
    for i, nm in enumerate(names):
        key = str(nm)
        val = float(pvec[i])
        if key.startswith("p[") and "->" in key:
            # Transition probability parameter; not a per-regime regression coefficient.
            continue
        if key.endswith("]") and "[" in key:
            base, idx = key.rsplit("[", 1)
            idx = idx[:-1]
            if idx.isdigit():
                r = int(idx)
                if 0 <= r < n_regimes:
                    per_regime[r][base] = val
                    continue
        common[key] = val

    for r in range(n_regimes):
        for k, v in common.items():
            if k not in per_regime[r]:
                per_regime[r][k] = v

    variances: List[float] = []
    if hasattr(res, "sigma2"):
        sig = np.asarray(res.sigma2, dtype=float)
        variances = sig.tolist() if sig.ndim else [float(sig)]

    return {
        "regime_parameters": per_regime,
        "regime_variances": variances,
        "transition_matrix": np.asarray(trans_mat, dtype=float).tolist(),
        "smoothed_probabilities": smoothed,
        "expected_durations": expected_durations,
        "diagnostics": {
            "log_likelihood": float(res.llf),
            "aic": float(res.aic),
            "bic": float(res.bic),
        },
    }

