"""
Causal discovery and Granger causality.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _get_matrix(df: pd.DataFrame, columns: List[str]) -> Tuple[np.ndarray, pd.Index]:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    view = df[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(view) < 50:
        raise ValueError("inputs must have at least 50 aligned non-null rows")
    return view.to_numpy(dtype=float), view.index


def discover_causal_graph(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from statsmodels.stats.multitest import multipletests
    from tigramite import data_processing as pp
    from tigramite.independence_tests.cmiknn import CMIknn
    from tigramite.independence_tests.gpdc import GPDC
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI
    from tigramite.lpcmci import LPCMCI

    dataframe_name = str(params["dataframe_name"])
    columns = params["columns"]
    max_lag = int(params.get("max_lag", 5))
    algorithm = str(params.get("algorithm", "pcmci")).lower()
    independence_test = str(params.get("independence_test", "parcorr")).lower()
    significance_level = float(params.get("significance_level", 0.05))
    fdr_correction = bool(params.get("fdr_correction", True))

    if not isinstance(columns, list) or len(columns) < 2:
        raise ValueError("columns must be an array with at least 2 entries")
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    if not (0 < significance_level < 1):
        raise ValueError("significance_level must be in (0, 1)")

    df = registry.get(dataframe_name)
    cols = [str(c) for c in columns]
    X, idx = _get_matrix(df, cols)

    # Tigramite expects (T, N) array.
    dataframe = pp.DataFrame(X, var_names=cols)

    if independence_test == "parcorr":
        cond_ind_test = ParCorr()
    elif independence_test == "gpdc":
        cond_ind_test = GPDC()
    elif independence_test == "cmiknn":
        cond_ind_test = CMIknn()
    else:
        raise ValueError("independence_test must be one of: parcorr, gpdc, cmiknn")

    if algorithm in {"pcmci", "pcmci_plus"}:
        pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)
        if algorithm == "pcmci_plus":
            res = pcmci.run_pcmciplus(tau_max=max_lag, pc_alpha=None)
        else:
            res = pcmci.run_pcmci(tau_max=max_lag, pc_alpha=None)
    elif algorithm == "lpcmci":
        lpcmci = LPCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)
        res = lpcmci.run_lpcmci(tau_max=max_lag, pc_alpha=None)
    else:
        raise ValueError("algorithm must be one of: pcmci, pcmci_plus, lpcmci")

    p_matrix = np.asarray(res["p_matrix"], dtype=float)
    val_matrix = np.asarray(res["val_matrix"], dtype=float)
    n_vars = int(val_matrix.shape[0])

    # Determine significant links with optional FDR correction.
    sig = np.zeros_like(p_matrix, dtype=bool)
    pvals = p_matrix.reshape(-1)
    finite_mask = np.isfinite(pvals)
    if fdr_correction:
        rej = np.zeros_like(pvals, dtype=bool)
        if np.any(finite_mask):
            rej_finite, _, _, _ = multipletests(pvals[finite_mask], alpha=significance_level, method="fdr_bh")
            rej[finite_mask] = rej_finite
        sig = rej.reshape(p_matrix.shape)
    else:
        sig = (p_matrix < significance_level) & np.isfinite(p_matrix)

    causal_graph: Dict[str, List[Dict[str, Any]]] = {t: [] for t in cols}
    significant_links: List[Dict[str, Any]] = []
    autocorrelations: Dict[str, List[Dict[str, Any]]] = {t: [] for t in cols}

    for j in range(n_vars):
        for i in range(n_vars):
            for tau in range(0, max_lag + 1):
                if not sig[i, j, tau]:
                    continue
                strength = float(val_matrix[i, j, tau])
                pv = float(p_matrix[i, j, tau])
                link = {"source": cols[i], "target": cols[j], "lag": int(tau), "strength": strength, "pvalue": pv}
                causal_graph[cols[j]].append(link)
                significant_links.append(link)
                if i == j:
                    autocorrelations[cols[j]].append(link)

    # Visualization data for downstream plotting.
    viz = {
        "nodes": [{"id": c, "label": c} for c in cols],
        "edges": [
            {
                "source": l["source"],
                "target": l["target"],
                "lag": l["lag"],
                "weight": l["strength"],
                "pvalue": l["pvalue"],
            }
            for l in significant_links
        ],
    }

    summary_parts: List[str] = []
    summary_parts.append(f"Found {len(significant_links)} significant links at alpha={significance_level}.")
    by_target = {c: len(causal_graph[c]) for c in cols}
    top_targets = sorted(by_target.items(), key=lambda kv: kv[1], reverse=True)[:3]
    if top_targets:
        summary_parts.append("Top targets by number of parents: " + ", ".join(f"{k}({v})" for k, v in top_targets) + ".")

    return {
        "causal_graph": causal_graph,
        "adjacency_matrix": val_matrix.astype(float).tolist(),
        "significant_links": significant_links,
        "autocorrelations": autocorrelations,
        "graph_summary": " ".join(summary_parts),
        "visualization_data": viz,
    }


def test_granger_causality(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from statsmodels.tsa.stattools import grangercausalitytests

    dataframe_name = str(params["dataframe_name"])
    cause_column = str(params["cause_column"])
    effect_column = str(params["effect_column"])
    max_lag = int(params.get("max_lag", 5))
    test = str(params.get("test", "ssr_ftest"))

    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")

    df = registry.get(dataframe_name)
    if cause_column not in df.columns:
        raise KeyError(f"Column not found: {cause_column}")
    if effect_column not in df.columns:
        raise KeyError(f"Column not found: {effect_column}")

    y = pd.to_numeric(df[effect_column], errors="coerce")
    x = pd.to_numeric(df[cause_column], errors="coerce")
    aligned = pd.concat([y, x], axis=1, join="inner").dropna()
    if len(aligned) < (max_lag + 5):
        raise ValueError("insufficient aligned observations for requested max_lag")

    # statsmodels expects array with columns [y, x].
    data = aligned.to_numpy(dtype=float)
    results = grangercausalitytests(data, maxlag=max_lag, verbose=False)

    granger_results: Dict[str, Any] = {}
    best_p = 1.0
    best_lag = 1
    for lag, res in results.items():
        test_res = res[0].get(test)
        if not test_res:
            continue
        stat, pval, _, _ = test_res
        granger_results[str(lag)] = {"statistic": float(stat), "pvalue": float(pval)}
        if float(pval) < best_p:
            best_p = float(pval)
            best_lag = int(lag)

    is_causal = bool(best_p < 0.05)

    # Reverse direction.
    data_rev = aligned[[cause_column, effect_column]].to_numpy(dtype=float)
    results_rev = grangercausalitytests(data_rev, maxlag=max_lag, verbose=False)
    rev_out: Dict[str, Any] = {}
    for lag, res in results_rev.items():
        test_res = res[0].get(test)
        if not test_res:
            continue
        stat, pval, _, _ = test_res
        rev_out[str(lag)] = {"statistic": float(stat), "pvalue": float(pval)}

    interp = (
        f"Best p-value is {best_p:.4g} at lag {best_lag}. "
        + ("Evidence of Granger causality." if is_causal else "No evidence of Granger causality at 5% level.")
    )

    return {
        "granger_results": granger_results,
        "optimal_lag": best_lag,
        "is_causal": is_causal,
        "bidirectional": {"reverse_direction": rev_out},
        "interpretation": interp,
    }

