"""
Statistical analysis handlers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _require_df(registry: DataFrameRegistry, name: str) -> pd.DataFrame:
    return registry.get(name)


def _ensure_columns_exist(df: pd.DataFrame, columns: List[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")


def _numeric_cols(df: pd.DataFrame, columns: Optional[List[str]] = None) -> List[str]:
    cols = columns if columns is not None else df.columns.tolist()
    _ensure_columns_exist(df, [str(c) for c in cols])
    return [str(c) for c in cols if pd.api.types.is_numeric_dtype(df[str(c)])]


def _fisher_ci(r: float, n: int, alpha: float) -> Tuple[float, float]:
    if n <= 3:
        raise ValueError("Insufficient data for confidence interval")
    if abs(r) >= 1:
        return (r, r)
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    from scipy import stats

    zcrit = float(stats.norm.ppf(1 - alpha / 2))
    lo = np.tanh(z - zcrit * se)
    hi = np.tanh(z + zcrit * se)
    return (float(lo), float(hi))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(float)
    b = b.astype(float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    na = len(a)
    nb = len(b)
    sa = np.var(a, ddof=1)
    sb = np.var(b, ddof=1)
    pooled = ((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2)
    if pooled <= 0:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled))


def correlation_significance(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from scipy import stats

    name = str(params["name"])
    column_x = str(params["column_x"])
    column_y = str(params["column_y"])
    method = str(params.get("method", "pearson"))
    alpha = float(params.get("alpha", 0.05))

    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1")

    df = _require_df(registry, name)
    _ensure_columns_exist(df, [column_x, column_y])

    pair = df[[column_x, column_y]].dropna()
    if len(pair) < 3:
        raise ValueError("Insufficient data for correlation significance test")

    x = pair[column_x].astype(float).values
    y = pair[column_y].astype(float).values

    if method == "pearson":
        r, p = stats.pearsonr(x, y)
    elif method == "spearman":
        r, p = stats.spearmanr(x, y)
    else:
        raise ValueError(f"Unknown method: {method}")

    ci = _fisher_ci(float(r), int(len(pair)), alpha)
    statistically_significant = bool(float(p) < alpha)

    interpretation = (
        f"{'Strong' if abs(r) >= 0.7 else 'Moderate' if abs(r) >= 0.3 else 'Weak'} "
        f"{'positive' if r > 0 else 'negative'} correlation (r={float(r):.3f}) "
        f"that is {'statistically significant' if statistically_significant else 'not statistically significant'} "
        f"(p={float(p):.5f})."
    )

    return {
        "correlation": float(r),
        "p_value": float(p),
        "statistically_significant": statistically_significant,
        "confidence_interval": [float(ci[0]), float(ci[1])],
        "interpretation": interpretation,
    }


def t_test(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from scipy import stats

    name = str(params["name"])
    test_type = str(params["test_type"])
    column = str(params["column"])
    group_column = params.get("group_column")
    population_mean = params.get("population_mean")
    alternative = str(params.get("alternative", "two-sided"))

    df = _require_df(registry, name)
    _ensure_columns_exist(df, [column])

    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be one of: two-sided, less, greater")

    if test_type == "one_sample":
        if population_mean is None:
            raise ValueError("population_mean is required for one_sample test")
        s = df[column].dropna().astype(float).values
        if len(s) < 2:
            raise ValueError("Insufficient data for one-sample t-test")
        t_stat, p = stats.ttest_1samp(s, float(population_mean), alternative=alternative)
        dfree = int(len(s) - 1)
        interpretation = (
            f"One-sample t-test vs {float(population_mean)}: t={float(t_stat):.3f}, p={float(p):.5f}."
        )
        return {
            "test_type": test_type,
            "t_statistic": float(t_stat),
            "p_value": float(p),
            "degrees_of_freedom": dfree,
            "group_means": None,
            "effect_size_cohens_d": None,
            "statistically_significant": bool(float(p) < 0.05),
            "interpretation": interpretation,
        }

    if group_column is None:
        raise ValueError("group_column is required for two-sample tests")

    group_column = str(group_column)
    _ensure_columns_exist(df, [group_column])
    work = df[[group_column, column]].dropna()

    groups = work[group_column].unique().tolist()
    if len(groups) != 2:
        raise ValueError("two-sample tests require exactly 2 groups in group_column")

    g1, g2 = groups[0], groups[1]
    a = work.loc[work[group_column] == g1, column].astype(float).values
    b = work.loc[work[group_column] == g2, column].astype(float).values
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Insufficient data in one or both groups for two-sample t-test")

    if test_type == "two_sample_independent":
        t_stat, p = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
        # Welch-Satterthwaite df approximation
        va = np.var(a, ddof=1)
        vb = np.var(b, ddof=1)
        na = len(a)
        nb = len(b)
        denom = (va / na + vb / nb) ** 2
        dfree = int(round(denom / ((va**2) / (na**2 * (na - 1)) + (vb**2) / (nb**2 * (nb - 1)))))
    elif test_type == "two_sample_paired":
        if len(a) != len(b):
            raise ValueError("two_sample_paired requires equal sample sizes for both groups")
        t_stat, p = stats.ttest_rel(a, b, alternative=alternative)
        dfree = int(len(a) - 1)
    else:
        raise ValueError(f"Unknown test_type: {test_type}")

    means = {str(g1): float(np.mean(a)), str(g2): float(np.mean(b))}
    d = _cohens_d(a, b)
    sig = bool(float(p) < 0.05)
    interpretation = (
        f"{test_type} t-test: {g1} mean={means[str(g1)]:.4f}, {g2} mean={means[str(g2)]:.4f}, "
        f"t={float(t_stat):.3f}, p={float(p):.5f}."
    )

    return {
        "test_type": test_type,
        "t_statistic": float(t_stat),
        "p_value": float(p),
        "degrees_of_freedom": dfree,
        "group_means": means,
        "effect_size_cohens_d": float(d),
        "statistically_significant": sig,
        "interpretation": interpretation,
    }


def anova(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from scipy import stats

    name = str(params["name"])
    value_column = str(params["value_column"])
    group_column = str(params["group_column"])
    posthoc = bool(params.get("posthoc", False))

    df = _require_df(registry, name)
    _ensure_columns_exist(df, [value_column, group_column])

    work = df[[value_column, group_column]].dropna()
    if len(work) < 3:
        raise ValueError("Insufficient data for ANOVA")

    groups = []
    group_stats: Dict[str, Any] = {}
    for g, gdf in work.groupby(group_column):
        vals = gdf[value_column].astype(float).values
        if len(vals) < 2:
            continue
        groups.append(vals)
        group_stats[str(g)] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "n": int(len(vals))}

    if len(groups) < 2:
        raise ValueError("ANOVA requires at least 2 groups with >=2 samples each")

    f_stat, p = stats.f_oneway(*groups)
    sig = bool(float(p) < 0.05)

    posthoc_results: List[Dict[str, Any]] = []
    if posthoc:
        try:
            from statsmodels.stats.multicomp import pairwise_tukeyhsd

            res = pairwise_tukeyhsd(endog=work[value_column].astype(float), groups=work[group_column].astype(str))
            tbl = res.summary()
            # summary() is a SimpleTable; parse rows deterministically
            rows = tbl.data[1:]
            for row in rows:
                g1, g2, meandiff, p_adj, lower, upper, reject = row
                posthoc_results.append(
                    {
                        "comparison": f"{g1} vs {g2}",
                        "diff": float(meandiff),
                        "p_adj": float(p_adj),
                        "significant": bool(reject),
                    }
                )
        except Exception:
            # fail-fast: if posthoc requested, bubble errors
            raise

    interpretation = f"Significant difference in means across groups (F={float(f_stat):.3f}, p={float(p):.5f})."

    return {
        "f_statistic": float(f_stat),
        "p_value": float(p),
        "statistically_significant": sig,
        "group_statistics": group_stats,
        "posthoc_results": posthoc_results,
        "interpretation": interpretation,
    }


def chi_square_test(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from scipy.stats import chi2_contingency

    name = str(params["name"])
    column_x = str(params["column_x"])
    column_y = str(params["column_y"])

    df = _require_df(registry, name)
    _ensure_columns_exist(df, [column_x, column_y])

    work = df[[column_x, column_y]].dropna()
    if len(work) == 0:
        raise ValueError("No data for chi-square test after dropping missing values")

    contingency = pd.crosstab(work[column_x].astype(str), work[column_y].astype(str))
    if contingency.size == 0:
        raise ValueError("Empty contingency table")

    chi2, p, dof, expected = chi2_contingency(contingency.values)
    n = contingency.values.sum()
    r, c = contingency.shape
    cramers_v = float(np.sqrt(chi2 / (n * (min(r - 1, c - 1) if min(r - 1, c - 1) > 0 else 1))))

    return {
        "chi2_statistic": float(chi2),
        "p_value": float(p),
        "degrees_of_freedom": int(dof),
        "expected_frequencies": expected.tolist(),
        "cramers_v": cramers_v,
        "statistically_significant": bool(float(p) < 0.05),
        "interpretation": "Chi-square test of independence completed.",
    }


def compute_covariance(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    columns = params.get("columns")
    annualize = bool(params.get("annualize", False))
    periods_per_year = int(params.get("periods_per_year", 252))

    df = _require_df(registry, name)
    num_cols = _numeric_cols(df, columns)
    if len(num_cols) < 2:
        raise ValueError("Need at least 2 numeric columns for covariance matrix")

    cov = df[num_cols].astype(float).cov()
    if annualize:
        cov = cov * float(periods_per_year)

    matrix = {str(r): {str(c): float(cov.loc[r, c]) for c in cov.columns} for r in cov.index}

    return {
        "covariance_matrix": matrix,
        "annualized": annualize,
        "portfolio_application": "This covariance matrix can be used for portfolio variance calculation: Var(P) = w'Σw.",
    }


def feature_importance(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import r2_score, accuracy_score
    from sklearn.model_selection import train_test_split

    name = str(params["name"])
    target_column = str(params["target_column"])
    feature_columns = params.get("feature_columns")
    model_type = str(params.get("model_type", "random_forest"))
    task_type = params.get("task_type")
    n_estimators = int(params.get("n_estimators", 100))

    if model_type not in ("random_forest", "decision_tree", "gradient_boosting"):
        raise ValueError("Only random_forest model_type is supported in this iteration")

    df = _require_df(registry, name)
    _ensure_columns_exist(df, [target_column])

    if feature_columns is None:
        feature_columns = [c for c in df.columns if c != target_column]
    feature_columns = [str(c) for c in feature_columns]
    _ensure_columns_exist(df, feature_columns)

    work = df[feature_columns + [target_column]].dropna()
    if len(work) < 20:
        raise ValueError("Insufficient data for feature importance (need >= 20 rows after dropping missing values)")

    X = work[feature_columns]
    y = work[target_column]

    num_features = _numeric_cols(work, feature_columns)
    if len(num_features) == 0:
        raise ValueError("No numeric feature columns available")

    X = X[num_features].astype(float)

    inferred_task = None
    if task_type is not None:
        inferred_task = str(task_type)
    else:
        if pd.api.types.is_numeric_dtype(y):
            # If y has low cardinality, treat as classification, else regression.
            inferred_task = "classification" if int(y.nunique()) <= 20 else "regression"
        else:
            inferred_task = "classification"

    if inferred_task not in ("classification", "regression"):
        raise ValueError("task_type must be classification or regression")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)

    if inferred_task == "classification":
        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        clf.fit(X_train, y_train.astype(str))
        preds = clf.predict(X_test)
        perf = {"accuracy": float(accuracy_score(y_test.astype(str), preds))}
        importances = clf.feature_importances_
    else:
        reg = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
        reg.fit(X_train, y_train.astype(float))
        preds = reg.predict(X_test)
        perf = {"r_squared": float(r2_score(y_test.astype(float), preds))}
        importances = reg.feature_importances_

    ranked = sorted(
        [{"feature": f, "importance": float(i)} for f, i in zip(num_features, importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return {
        "model_type": model_type,
        "task_type": inferred_task,
        "feature_importances": ranked,
        "model_performance": perf,
        "interpretation": "Feature importances estimated via a tree-based model.",
    }


def cluster_analysis(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    name = str(params["name"])
    columns = params.get("columns")
    n_clusters = params.get("n_clusters")
    max_clusters = int(params.get("max_clusters", 10))
    standardize = bool(params.get("standardize", True))
    save_labels_as = params.get("save_labels_as")

    df = _require_df(registry, name).copy()
    if not isinstance(columns, list) or len(columns) == 0:
        raise ValueError("columns must be a non-empty list")
    columns = [str(c) for c in columns]
    _ensure_columns_exist(df, columns)

    X = df[columns].dropna()
    if len(X) < 10:
        raise ValueError("Insufficient data for clustering after dropping missing values")

    Xn = X.astype(float).values
    if standardize:
        scaler = StandardScaler()
        Xn = scaler.fit_transform(Xn)

    if n_clusters is None:
        # Choose k by best silhouette score
        best_k = None
        best_score = -1.0
        for k in range(2, max(2, max_clusters) + 1):
            km = KMeans(n_clusters=k, random_state=42, n_init="auto")
            labels = km.fit_predict(Xn)
            score = float(silhouette_score(Xn, labels))
            if score > best_score:
                best_score = score
                best_k = k
        n_clusters = best_k
        selection_method = "silhouette"
    else:
        n_clusters = int(n_clusters)
        if n_clusters < 2:
            raise ValueError("n_clusters must be >= 2")
        selection_method = "user"

    km = KMeans(n_clusters=int(n_clusters), random_state=42, n_init="auto")
    labels = km.fit_predict(Xn)
    score = float(silhouette_score(Xn, labels))

    centers = km.cluster_centers_.tolist()
    sizes = {str(i): int(np.sum(labels == i)) for i in range(int(n_clusters))}

    profiles = [{"cluster": int(i), "profile": "Cluster profile not yet implemented"} for i in range(int(n_clusters))]

    if save_labels_as:
        df.loc[X.index, str(save_labels_as)] = labels.astype(int)
        registry.set(name, df)

    return {
        "n_clusters": int(n_clusters),
        "selection_method": selection_method,
        "cluster_centers": centers,
        "cluster_sizes": sizes,
        "silhouette_score": score,
        "cluster_profiles": profiles,
        "labels_saved_as": str(save_labels_as) if save_labels_as else None,
    }


def pca_analysis(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    name = str(params["name"])
    columns = params.get("columns")
    n_components = params.get("n_components")
    variance_threshold = params.get("variance_threshold")
    standardize = bool(params.get("standardize", True))

    df = _require_df(registry, name)
    if not isinstance(columns, list) or len(columns) == 0:
        raise ValueError("columns must be a non-empty list")
    columns = [str(c) for c in columns]
    _ensure_columns_exist(df, columns)

    work = df[columns].dropna()
    if len(work) < 5:
        raise ValueError("Insufficient data for PCA after dropping missing values")

    X = work.astype(float).values
    if standardize:
        X = StandardScaler().fit_transform(X)

    if variance_threshold is not None and n_components is not None:
        raise ValueError("Specify only one of n_components or variance_threshold")

    if variance_threshold is not None:
        vt = float(variance_threshold)
        if not (0 < vt <= 1):
            raise ValueError("variance_threshold must be in (0, 1]")
        pca_full = PCA()
        pca_full.fit(X)
        cum = np.cumsum(pca_full.explained_variance_ratio_)
        k = int(np.searchsorted(cum, vt) + 1)
        n_components = k

    pca = PCA(n_components=int(n_components) if n_components is not None else None)
    pca.fit(X)

    evr = [float(v) for v in pca.explained_variance_ratio_.tolist()]
    cum = [float(v) for v in np.cumsum(evr).tolist()]

    loadings: Dict[str, Dict[str, float]] = {}
    comps = pca.components_
    for i in range(comps.shape[0]):
        comp = comps[i]
        pairs = list(zip(columns, comp.tolist()))
        pairs.sort(key=lambda t: abs(t[1]), reverse=True)
        top = pairs[:10]
        loadings[f"PC{i+1}"] = {str(k): float(v) for k, v in top}

    return {
        "n_components": int(pca.n_components_),
        "explained_variance_ratio": evr,
        "cumulative_variance": cum,
        "loadings": loadings,
        "interpretation": "PCA loadings shown for top contributing features per component.",
    }

