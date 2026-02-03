# MCP Server for Machine Learning Data Analysis

## Executive Summary

This document outlines the comprehensive design and implementation plan for an MCP (Model Context Protocol) server that provides AI agents with robust machine learning and data analysis capabilities. The server is architected to enable systematic, step-by-step data analysis workflows for financial time-series and tabular data, following MCP best practices for cross-LLM interoperability.

## Design Philosophy

### Core Principles

1. **Tool Granularity**: Each tool performs one logical, well-scoped task. Tools are grouped by domain but remain individually invocable.

2. **Insight-Oriented**: Tools return meaningful, interpretable results—not just raw numbers. Every output should help the agent understand relationships and patterns.

3. **Progressive Disclosure**: For large datasets, tools support chunking and pagination to prevent context overflow.

4. **Error Resilience**: All tools handle errors gracefully with descriptive messages that help the agent course-correct.

5. **Library Transparency**: Tool descriptions expose underlying libraries and methodologies so agents can make informed decisions about which tools to use.

6. **Stateful Session Management**: The server maintains a session-based dataframe registry, allowing tools to reference previously loaded data without re-transmission.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     MCP Server (Node.js 22)                      │
├─────────────────────────────────────────────────────────────────┤
│  Transport Layer: STDIO (local) + HTTP/SSE (remote)             │
├─────────────────────────────────────────────────────────────────┤
│  Session Manager          │  DataFrame Registry                  │
│  - Handles lifecycle      │  - Named dataframe storage           │
│  - Context tracking       │  - Automatic cleanup                 │
├───────────────────────────┴──────────────────────────────────────┤
│                        Tool Categories                           │
├──────────────┬──────────────┬──────────────┬────────────────────┤
│ Data Prep    │ EDA          │ Statistics   │ Time Series        │
│ (8 tools)    │ (9 tools)    │ (8 tools)    │ (10 tools)         │
├──────────────┴──────────────┴──────────────┴────────────────────┤
│                    Python Bridge (child_process)                 │
│              Pandas | NumPy | SciPy | Scikit-learn              │
│              Statsmodels | Matplotlib | Seaborn                  │
└─────────────────────────────────────────────────────────────────┘
```

### Execution Model

The MCP server runs in Node.js 22 but delegates data analysis operations to Python scripts via a child process bridge. This approach leverages:
- **Node.js**: For MCP protocol handling, session management, and async I/O
- **Python**: For the mature data science ecosystem (Pandas, NumPy, Scikit-learn, Statsmodels)

---

## Tool Inventory

### Category 1: Data Preparation and Preprocessing (8 Tools)

#### 1.1 `load_data`
**Purpose**: Load data from CSV, Excel, Parquet, or JSON into a named DataFrame in the session registry.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `source` | string | Yes | File path or URL to data source |
| `format` | enum | No | Auto-detected. Options: `csv`, `excel`, `parquet`, `json` |
| `name` | string | Yes | Identifier for this DataFrame in the session |
| `parse_dates` | string[] | No | Column names to parse as datetime |
| `index_col` | string | No | Column to use as index |
| `nrows` | number | No | Limit rows loaded (for sampling large files) |

**Returns**: 
```json
{
  "success": true,
  "name": "prices",
  "shape": [1000, 15],
  "columns": ["date", "open", "high", "low", "close", "volume"],
  "dtypes": {"date": "datetime64", "open": "float64", ...},
  "memory_usage_mb": 0.12
}
```

**Libraries**: Pandas (`read_csv`, `read_excel`, `read_parquet`, `read_json`), Dask (for files >100MB)

---

#### 1.2 `get_data_info`
**Purpose**: Retrieve comprehensive metadata about a loaded DataFrame including shape, types, missing values, and memory usage.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |

**Returns**:
```json
{
  "name": "prices",
  "shape": [1000, 15],
  "columns": [
    {"name": "date", "dtype": "datetime64", "missing": 0, "missing_pct": 0.0},
    {"name": "close", "dtype": "float64", "missing": 5, "missing_pct": 0.5}
  ],
  "memory_usage_mb": 0.12,
  "index_type": "RangeIndex",
  "is_time_series": true,
  "date_range": {"start": "2020-01-01", "end": "2024-12-31"}
}
```

**Libraries**: Pandas (`info()`, `dtypes`, `isnull()`, `memory_usage()`)

---

#### 1.3 `clean_missing_values`
**Purpose**: Handle missing values through various strategies (drop, fill, interpolate).

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `strategy` | enum | Yes | `drop_rows`, `drop_cols`, `fill_mean`, `fill_median`, `fill_mode`, `fill_value`, `fill_forward`, `fill_backward`, `interpolate` |
| `columns` | string[] | No | Specific columns to apply strategy (default: all) |
| `fill_value` | any | No | Value to use when strategy is `fill_value` |
| `threshold` | number | No | For `drop_cols`: drop if >threshold% missing |

**Returns**:
```json
{
  "rows_before": 1000,
  "rows_after": 995,
  "rows_affected": 5,
  "columns_affected": ["close", "volume"],
  "strategy_applied": "fill_forward"
}
```

**Libraries**: Pandas (`dropna()`, `fillna()`, `interpolate()`)

---

#### 1.4 `handle_outliers`
**Purpose**: Detect and optionally handle outliers using statistical methods.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | No | Columns to analyze (default: all numeric) |
| `method` | enum | Yes | `zscore`, `iqr`, `mad` (median absolute deviation) |
| `threshold` | number | No | Z-score threshold (default: 3) or IQR multiplier (default: 1.5) |
| `action` | enum | No | `detect_only`, `clip`, `remove`, `replace_median` |

**Returns**:
```json
{
  "outliers_detected": {
    "close": {"count": 12, "indices": [45, 89, 234, ...], "values": [...]},
    "volume": {"count": 8, "indices": [...], "values": [...]}
  },
  "action_taken": "clip",
  "rows_affected": 18
}
```

**Libraries**: SciPy (`stats.zscore`), NumPy, Pandas

---

#### 1.5 `transform_columns`
**Purpose**: Apply transformations to columns (scaling, encoding, type conversion).

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `transformations` | object[] | Yes | Array of transformation specs |

**Transformation Spec**:
```json
{
  "column": "price",
  "operation": "standardize",  // or "normalize", "log", "log1p", "to_datetime", "to_category", "one_hot"
  "new_column": "price_scaled", // optional, overwrites if not provided
  "params": {}  // operation-specific parameters
}
```

**Returns**:
```json
{
  "transformations_applied": 3,
  "new_columns": ["price_scaled", "sector_encoded"],
  "columns_modified": ["date"]
}
```

**Libraries**: Scikit-learn (`StandardScaler`, `MinMaxScaler`), Pandas

---

#### 1.6 `compute_returns`
**Purpose**: Calculate financial returns (simple or log) from price series.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `price_column` | string | Yes | Column containing prices |
| `return_type` | enum | No | `simple` (default) or `log` |
| `periods` | number | No | Periods for return calculation (default: 1) |
| `result_column` | string | No | Name for new column (default: `{price_column}_return`) |

**Returns**:
```json
{
  "result_column": "close_return",
  "return_type": "simple",
  "periods": 1,
  "stats": {
    "mean": 0.0012,
    "std": 0.018,
    "min": -0.12,
    "max": 0.09,
    "skewness": -0.5,
    "kurtosis": 4.2
  }
}
```

**Libraries**: Pandas (`pct_change()`, `np.log()`)

---

#### 1.7 `compute_rolling_stats`
**Purpose**: Calculate rolling window statistics (mean, std, min, max, etc.).

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to compute rolling stats on |
| `window` | number | Yes | Window size in periods |
| `statistics` | string[] | Yes | `mean`, `std`, `min`, `max`, `sum`, `var`, `skew`, `kurt` |
| `min_periods` | number | No | Minimum observations required (default: window) |

**Returns**:
```json
{
  "columns_created": ["close_rolling_mean_20", "close_rolling_std_20"],
  "window": 20,
  "null_rows_created": 19
}
```

**Libraries**: Pandas (`rolling()`)

---

#### 1.8 `filter_data`
**Purpose**: Filter/slice DataFrame by conditions, date ranges, or row indices.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `conditions` | object[] | No | Filter conditions `[{column, operator, value}]` |
| `date_range` | object | No | `{start: "2020-01-01", end: "2024-12-31"}` |
| `rows` | object | No | `{start: 0, end: 100}` or `{head: 50}` or `{tail: 50}` |
| `columns` | string[] | No | Columns to select |
| `save_as` | string | No | Save filtered result as new DataFrame |

**Returns**:
```json
{
  "rows_before": 1000,
  "rows_after": 250,
  "conditions_applied": 2,
  "saved_as": "filtered_prices"
}
```

**Libraries**: Pandas (boolean indexing, `query()`)

---

### Category 2: Exploratory Data Analysis (9 Tools)

#### 2.1 `summarize_statistics`
**Purpose**: Generate comprehensive summary statistics for numeric columns.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | No | Specific columns (default: all numeric) |
| `percentiles` | number[] | No | Custom percentiles (default: [25, 50, 75]) |
| `include_distribution` | bool | No | Include skewness, kurtosis (default: true) |

**Returns**:
```json
{
  "statistics": {
    "close": {
      "count": 1000,
      "mean": 150.23,
      "std": 25.67,
      "min": 95.00,
      "25%": 130.50,
      "50%": 148.00,
      "75%": 168.25,
      "max": 220.00,
      "skewness": 0.35,
      "kurtosis": 2.8,
      "interpretation": "Approximately normal distribution with slight positive skew"
    }
  }
}
```

**Libraries**: Pandas (`describe()`), SciPy (`stats.skew`, `stats.kurtosis`)

---

#### 2.2 `value_counts`
**Purpose**: Get frequency distribution for categorical columns.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to analyze |
| `normalize` | bool | No | Return proportions instead of counts |
| `top_n` | number | No | Limit to top N values |
| `include_cumulative` | bool | No | Include cumulative percentages |

**Returns**:
```json
{
  "column": "sector",
  "unique_count": 11,
  "distribution": [
    {"value": "Technology", "count": 250, "percentage": 25.0, "cumulative": 25.0},
    {"value": "Healthcare", "count": 180, "percentage": 18.0, "cumulative": 43.0}
  ]
}
```

**Libraries**: Pandas (`value_counts()`)

---

#### 2.3 `compute_correlation_matrix`
**Purpose**: Calculate pairwise correlation between numeric columns.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | No | Specific columns (default: all numeric) |
| `method` | enum | No | `pearson` (default), `spearman`, `kendall` |
| `min_periods` | number | No | Minimum observations for valid correlation |

**Returns**:
```json
{
  "method": "pearson",
  "matrix": {
    "close": {"close": 1.0, "volume": 0.15, "returns": 0.02},
    "volume": {"close": 0.15, "volume": 1.0, "returns": -0.08}
  },
  "strong_correlations": [
    {"pair": ["open", "close"], "correlation": 0.98, "interpretation": "Very strong positive"},
    {"pair": ["price", "volume"], "correlation": -0.72, "interpretation": "Strong negative"}
  ],
  "interpretation": "Open and Close prices are nearly perfectly correlated. Price shows strong inverse relationship with Volume."
}
```

**Libraries**: Pandas (`corr()`), SciPy (`stats.spearmanr`, `stats.kendalltau`)

---

#### 2.4 `plot_distribution`
**Purpose**: Generate histogram or KDE plot for numeric columns.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to plot |
| `plot_type` | enum | No | `histogram`, `kde`, `both` (default) |
| `bins` | number | No | Number of histogram bins (default: auto) |
| `title` | string | No | Custom plot title |
| `output_path` | string | No | Save location (default: temp file) |

**Returns**:
```json
{
  "plot_path": "/tmp/mcp_plots/dist_close_abc123.png",
  "plot_base64": "iVBORw0KGgo...",
  "statistics": {
    "mean": 150.23,
    "median": 148.00,
    "mode": 145.00,
    "distribution_shape": "approximately_normal"
  }
}
```

**Libraries**: Matplotlib, Seaborn (`histplot`, `kdeplot`)

---

#### 2.5 `plot_boxplot`
**Purpose**: Generate box plots for outlier visualization and distribution comparison.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | Yes | Columns to plot |
| `group_by` | string | No | Column to group by for comparison |
| `show_outliers` | bool | No | Highlight outliers (default: true) |
| `output_path` | string | No | Save location |

**Returns**:
```json
{
  "plot_path": "/tmp/mcp_plots/boxplot_abc123.png",
  "plot_base64": "iVBORw0KGgo...",
  "outlier_summary": {
    "close": {"outlier_count": 12, "iqr": 37.75, "lower_fence": 74.38, "upper_fence": 224.38}
  }
}
```

**Libraries**: Matplotlib, Seaborn (`boxplot`)

---

#### 2.6 `plot_scatter`
**Purpose**: Generate scatter plot to visualize relationship between two variables.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `x_column` | string | Yes | X-axis column |
| `y_column` | string | Yes | Y-axis column |
| `color_by` | string | No | Column for color encoding |
| `size_by` | string | No | Column for size encoding |
| `add_regression` | bool | No | Add regression line (default: false) |
| `output_path` | string | No | Save location |

**Returns**:
```json
{
  "plot_path": "/tmp/mcp_plots/scatter_abc123.png",
  "plot_base64": "iVBORw0KGgo...",
  "correlation": 0.85,
  "regression": {
    "slope": 1.23,
    "intercept": 5.67,
    "r_squared": 0.72
  }
}
```

**Libraries**: Matplotlib, Seaborn (`scatterplot`, `regplot`)

---

#### 2.7 `plot_correlation_heatmap`
**Purpose**: Generate correlation matrix heatmap visualization.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | No | Specific columns (default: all numeric) |
| `method` | enum | No | `pearson`, `spearman`, `kendall` |
| `annotate` | bool | No | Show correlation values (default: true) |
| `cmap` | string | No | Color map (default: `RdBu_r`) |
| `output_path` | string | No | Save location |

**Returns**:
```json
{
  "plot_path": "/tmp/mcp_plots/corr_heatmap_abc123.png",
  "plot_base64": "iVBORw0KGgo...",
  "interpretation": "The heatmap reveals strong positive correlations between open/close prices (0.98) and negative correlation between volatility and returns (-0.45)."
}
```

**Libraries**: Matplotlib, Seaborn (`heatmap`)

---

#### 2.8 `plot_time_series`
**Purpose**: Generate time series line plot with optional overlays.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `date_column` | string | No | Date column (or use index if datetime) |
| `value_columns` | string[] | Yes | Columns to plot |
| `secondary_y` | string[] | No | Columns on secondary y-axis |
| `highlight_periods` | object[] | No | `[{start, end, label, color}]` |
| `add_trend` | bool | No | Add trend line (default: false) |
| `output_path` | string | No | Save location |

**Returns**:
```json
{
  "plot_path": "/tmp/mcp_plots/timeseries_abc123.png",
  "plot_base64": "iVBORw0KGgo...",
  "observations": [
    "Sharp decline observed between 2020-03-01 and 2020-03-23",
    "Strong recovery trend from 2020-04-01 onwards",
    "Volatility spike detected in early March 2020"
  ]
}
```

**Libraries**: Matplotlib, Pandas plotting

---

#### 2.9 `profile_dataset`
**Purpose**: Generate comprehensive automated profiling report.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `minimal` | bool | No | Quick profile with key stats only (default: false) |
| `output_format` | enum | No | `json` (default), `html` |

**Returns**:
```json
{
  "overview": {
    "rows": 1000,
    "columns": 15,
    "missing_cells": 45,
    "missing_pct": 0.3,
    "duplicate_rows": 0,
    "memory_mb": 0.12
  },
  "column_profiles": [...],
  "warnings": [
    "Column 'id' has high cardinality (unique for every row) - may be identifier",
    "Column 'volume' has 12 outliers (>3 std from mean)",
    "Columns 'open' and 'close' have correlation >0.95 - possible multicollinearity"
  ],
  "recommendations": [
    "Consider removing 'id' column before modeling",
    "Address outliers in 'volume' before statistical analysis"
  ]
}
```

**Libraries**: ydata-profiling (optional), Pandas

---

### Category 3: Statistical Analysis (8 Tools)

#### 3.1 `correlation_significance`
**Purpose**: Test statistical significance of correlation between two variables.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column_x` | string | Yes | First variable |
| `column_y` | string | Yes | Second variable |
| `method` | enum | No | `pearson` (default), `spearman` |
| `alpha` | number | No | Significance level (default: 0.05) |

**Returns**:
```json
{
  "correlation": 0.85,
  "p_value": 0.00001,
  "statistically_significant": true,
  "confidence_interval": [0.82, 0.88],
  "interpretation": "Strong positive correlation (r=0.85) that is statistically significant (p<0.001). The relationship is unlikely to be due to chance."
}
```

**Libraries**: SciPy (`stats.pearsonr`, `stats.spearmanr`)

---

#### 3.2 `t_test`
**Purpose**: Perform t-test to compare means between groups or against a value.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `test_type` | enum | Yes | `one_sample`, `two_sample_independent`, `two_sample_paired` |
| `column` | string | Yes | Column to test |
| `group_column` | string | No | Column defining groups (for two-sample) |
| `population_mean` | number | No | Hypothesized mean (for one-sample) |
| `alternative` | enum | No | `two-sided` (default), `less`, `greater` |

**Returns**:
```json
{
  "test_type": "two_sample_independent",
  "t_statistic": 2.45,
  "p_value": 0.015,
  "degrees_of_freedom": 198,
  "group_means": {"Group A": 0.012, "Group B": 0.008},
  "effect_size_cohens_d": 0.35,
  "statistically_significant": true,
  "interpretation": "The mean return for Group A (1.2%) is significantly higher than Group B (0.8%) at α=0.05. Effect size is small to medium (d=0.35)."
}
```

**Libraries**: SciPy (`stats.ttest_ind`, `stats.ttest_1samp`, `stats.ttest_rel`)

---

#### 3.3 `anova`
**Purpose**: Perform one-way ANOVA to compare means across multiple groups.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `value_column` | string | Yes | Numeric column to analyze |
| `group_column` | string | Yes | Categorical column defining groups |
| `posthoc` | bool | No | Perform Tukey HSD post-hoc test (default: false) |

**Returns**:
```json
{
  "f_statistic": 5.67,
  "p_value": 0.001,
  "statistically_significant": true,
  "group_statistics": {
    "Tech": {"mean": 0.015, "std": 0.02, "n": 100},
    "Healthcare": {"mean": 0.008, "std": 0.018, "n": 80}
  },
  "posthoc_results": [
    {"comparison": "Tech vs Healthcare", "diff": 0.007, "p_adj": 0.02, "significant": true}
  ],
  "interpretation": "Significant difference in means across groups (F=5.67, p=0.001). Post-hoc analysis shows Tech returns significantly higher than Healthcare."
}
```

**Libraries**: SciPy (`stats.f_oneway`), statsmodels (`pairwise_tukeyhsd`)

---

#### 3.4 `chi_square_test`
**Purpose**: Test independence between categorical variables.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column_x` | string | Yes | First categorical column |
| `column_y` | string | Yes | Second categorical column |

**Returns**:
```json
{
  "chi2_statistic": 15.67,
  "p_value": 0.003,
  "degrees_of_freedom": 4,
  "expected_frequencies": [...],
  "cramers_v": 0.28,
  "statistically_significant": true,
  "interpretation": "Significant association between sector and market_regime (χ²=15.67, p=0.003). Effect size (Cramér's V=0.28) indicates moderate association."
}
```

**Libraries**: SciPy (`stats.chi2_contingency`)

---

#### 3.5 `compute_covariance`
**Purpose**: Calculate covariance matrix for portfolio risk analysis.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | No | Columns to include (default: all numeric) |
| `annualize` | bool | No | Annualize covariance (assumes daily data) |
| `periods_per_year` | number | No | Trading periods per year (default: 252) |

**Returns**:
```json
{
  "covariance_matrix": {...},
  "annualized": true,
  "portfolio_application": "This covariance matrix can be used for portfolio variance calculation: Var(P) = w'Σw where w is the weight vector and Σ is this covariance matrix."
}
```

**Libraries**: Pandas (`cov()`), NumPy

---

#### 3.6 `feature_importance`
**Purpose**: Determine feature importance using a simple tree-based model.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `target_column` | string | Yes | Target variable |
| `feature_columns` | string[] | No | Features to analyze (default: all numeric except target) |
| `model_type` | enum | No | `random_forest` (default), `decision_tree`, `gradient_boosting` |
| `task_type` | enum | No | `classification` or `regression` (auto-detected) |
| `n_estimators` | number | No | Number of trees (default: 100) |

**Returns**:
```json
{
  "model_type": "random_forest",
  "task_type": "regression",
  "feature_importances": [
    {"feature": "momentum_20d", "importance": 0.25, "rank": 1},
    {"feature": "volatility_10d", "importance": 0.18, "rank": 2},
    {"feature": "volume_ratio", "importance": 0.12, "rank": 3}
  ],
  "model_performance": {
    "r_squared": 0.65,
    "mse": 0.0012
  },
  "interpretation": "Momentum (20d) is the most predictive feature, explaining 25% of importance. The model achieves R²=0.65, indicating moderate predictive power."
}
```

**Libraries**: Scikit-learn (`RandomForestClassifier/Regressor`, `DecisionTreeClassifier/Regressor`)

---

#### 3.7 `cluster_analysis`
**Purpose**: Perform K-Means clustering to identify patterns/segments.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | Yes | Features to cluster on |
| `n_clusters` | number | No | Number of clusters (default: auto via elbow method) |
| `max_clusters` | number | No | Max clusters to test for elbow (default: 10) |
| `standardize` | bool | No | Standardize features before clustering (default: true) |
| `save_labels_as` | string | No | Column name to save cluster labels |

**Returns**:
```json
{
  "n_clusters": 3,
  "selection_method": "elbow",
  "cluster_centers": [...],
  "cluster_sizes": {"0": 350, "1": 420, "2": 230},
  "silhouette_score": 0.45,
  "cluster_profiles": [
    {"cluster": 0, "profile": "High volatility, low volume - likely turbulent market days"},
    {"cluster": 1, "profile": "Low volatility, high volume - calm trading days"},
    {"cluster": 2, "profile": "High volume, high returns - momentum days"}
  ],
  "labels_saved_as": "market_regime"
}
```

**Libraries**: Scikit-learn (`KMeans`, `silhouette_score`)

---

#### 3.8 `pca_analysis`
**Purpose**: Perform Principal Component Analysis for dimensionality reduction and pattern discovery.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `columns` | string[] | Yes | Features for PCA |
| `n_components` | number | No | Components to extract (default: min(n_features, n_samples)) |
| `variance_threshold` | number | No | Keep components explaining this much variance (e.g., 0.95) |
| `standardize` | bool | No | Standardize before PCA (default: true) |

**Returns**:
```json
{
  "n_components": 3,
  "explained_variance_ratio": [0.45, 0.25, 0.15],
  "cumulative_variance": [0.45, 0.70, 0.85],
  "loadings": {
    "PC1": {"close": 0.45, "volume": -0.32, ...},
    "PC2": {...}
  },
  "interpretation": "PC1 (45% variance) represents 'price level' (high loadings on OHLC). PC2 (25% variance) represents 'trading activity' (high loading on volume)."
}
```

**Libraries**: Scikit-learn (`PCA`)

---

### Category 4: Time Series Analysis (10 Tools)

#### 4.1 `test_stationarity`
**Purpose**: Test if a time series is stationary using Augmented Dickey-Fuller test.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to test |
| `max_lags` | number | No | Maximum lags for ADF test (default: auto) |
| `regression` | enum | No | `c` (constant), `ct` (constant+trend), `n` (none) |

**Returns**:
```json
{
  "adf_statistic": -2.45,
  "p_value": 0.12,
  "critical_values": {"1%": -3.43, "5%": -2.86, "10%": -2.57},
  "is_stationary": false,
  "interpretation": "The series is likely NON-STATIONARY (p=0.12 > 0.05). The ADF statistic (-2.45) fails to reject the null hypothesis of a unit root. Consider differencing the series.",
  "recommendation": "Apply first-order differencing to achieve stationarity. For price series, this typically converts to returns."
}
```

**Libraries**: Statsmodels (`adfuller`)

---

#### 4.2 `seasonal_decompose`
**Purpose**: Decompose time series into trend, seasonal, and residual components.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to decompose |
| `model` | enum | No | `additive` (default) or `multiplicative` |
| `period` | number | No | Seasonal period (auto-detected if not provided) |

**Returns**:
```json
{
  "model": "additive",
  "period_detected": 5,
  "components_saved": {
    "trend": "close_trend",
    "seasonal": "close_seasonal",
    "residual": "close_residual"
  },
  "seasonal_strength": 0.35,
  "trend_strength": 0.72,
  "interpretation": "Strong trend component (strength=0.72) with moderate seasonality (strength=0.35, period=5 suggesting weekly pattern). Residuals appear random."
}
```

**Libraries**: Statsmodels (`seasonal_decompose`)

---

#### 4.3 `plot_acf_pacf`
**Purpose**: Generate ACF and PACF plots for autocorrelation analysis.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to analyze |
| `lags` | number | No | Number of lags to plot (default: 40) |
| `alpha` | number | No | Significance level for CI (default: 0.05) |
| `output_path` | string | No | Save location |

**Returns**:
```json
{
  "plot_path": "/tmp/mcp_plots/acf_pacf_abc123.png",
  "plot_base64": "iVBORw0KGgo...",
  "significant_acf_lags": [1, 5, 10],
  "significant_pacf_lags": [1, 2],
  "suggested_arima_order": {"p": 2, "d": 0, "q": 1},
  "interpretation": "Significant ACF at lag 5 suggests weekly pattern. PACF cuts off after lag 2, suggesting AR(2) component. Suggested ARIMA(2,0,1) based on patterns."
}
```

**Libraries**: Statsmodels (`plot_acf`, `plot_pacf`)

---

#### 4.4 `fit_arima`
**Purpose**: Fit ARIMA model for time series forecasting.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to model |
| `order` | number[] | No | (p, d, q) order (auto-selected if not provided) |
| `seasonal_order` | number[] | No | (P, D, Q, s) for SARIMA |
| `forecast_periods` | number | No | Periods to forecast (default: 10) |

**Returns**:
```json
{
  "model": "ARIMA(2,1,1)",
  "order_selection": "auto (AIC minimization)",
  "aic": 1234.5,
  "bic": 1256.7,
  "coefficients": {
    "ar.L1": {"value": 0.65, "std_err": 0.05, "p_value": 0.001},
    "ar.L2": {"value": -0.23, "std_err": 0.04, "p_value": 0.008},
    "ma.L1": {"value": 0.45, "std_err": 0.06, "p_value": 0.001}
  },
  "residual_diagnostics": {
    "ljung_box_p": 0.45,
    "residuals_normal": true
  },
  "forecast": [
    {"period": 1, "value": 152.3, "lower_95": 148.1, "upper_95": 156.5},
    ...
  ],
  "interpretation": "AR(1) coefficient of 0.65 indicates moderate persistence - shocks partially carry forward. Model residuals pass diagnostic tests."
}
```

**Libraries**: Statsmodels (`ARIMA`), pmdarima (`auto_arima`)

---

#### 4.5 `fit_prophet`
**Purpose**: Fit Facebook Prophet model for forecasting with trend and seasonality.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `date_column` | string | Yes | Date column |
| `value_column` | string | Yes | Value column |
| `forecast_periods` | number | Yes | Periods to forecast |
| `yearly_seasonality` | bool | No | Include yearly seasonality (default: auto) |
| `weekly_seasonality` | bool | No | Include weekly seasonality (default: auto) |
| `daily_seasonality` | bool | No | Include daily seasonality (default: auto) |
| `holidays_country` | string | No | Country code for holidays (e.g., 'US') |

**Returns**:
```json
{
  "model": "Prophet",
  "components_detected": ["trend", "yearly", "weekly"],
  "changepoints": ["2020-03-15", "2021-01-04"],
  "forecast": [...],
  "component_plots_path": "/tmp/mcp_plots/prophet_components.png",
  "interpretation": "Prophet detected 2 significant trend changepoints. Yearly seasonality shows Q4 strength. Forecast suggests continued upward trend with ±8% uncertainty."
}
```

**Libraries**: Prophet

---

#### 4.6 `compute_volatility`
**Purpose**: Calculate rolling volatility and related risk metrics.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Returns column |
| `windows` | number[] | No | Window sizes (default: [10, 20, 60]) |
| `annualize` | bool | No | Annualize volatility (default: true) |
| `compute_var` | bool | No | Compute Value at Risk (default: false) |
| `var_confidence` | number | No | VaR confidence level (default: 0.95) |

**Returns**:
```json
{
  "volatility_columns_created": ["vol_10d", "vol_20d", "vol_60d"],
  "current_volatility": {
    "10d": 0.18,
    "20d": 0.21,
    "60d": 0.19
  },
  "volatility_regime": "elevated",
  "var_95": -0.028,
  "interpretation": "Current 20-day annualized volatility (21%) is above historical average (16%). VaR(95%) suggests 5% probability of daily loss exceeding 2.8%."
}
```

**Libraries**: Pandas, NumPy, SciPy

---

#### 4.7 `compute_rolling_correlation`
**Purpose**: Calculate rolling correlation between two time series.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column_x` | string | Yes | First series |
| `column_y` | string | Yes | Second series |
| `window` | number | Yes | Rolling window size |
| `min_periods` | number | No | Minimum observations (default: window) |

**Returns**:
```json
{
  "result_column": "rolling_corr_AAPL_SPY",
  "current_correlation": 0.85,
  "correlation_range": {"min": 0.45, "max": 0.92, "mean": 0.75},
  "correlation_stability": "moderate",
  "notable_periods": [
    {"start": "2020-03-01", "end": "2020-04-15", "avg_corr": 0.92, "note": "Correlation spike during market stress"}
  ],
  "interpretation": "Rolling correlation shows the relationship has strengthened recently (0.85 vs 0.75 avg). During March 2020, correlation spiked to 0.92 - typical flight-to-correlation during crises."
}
```

**Libraries**: Pandas (`rolling().corr()`)

---

#### 4.8 `test_cointegration`
**Purpose**: Test for cointegration between two non-stationary series.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column_x` | string | Yes | First series |
| `column_y` | string | Yes | Second series |
| `method` | enum | No | `engle_granger` (default), `johansen` |

**Returns**:
```json
{
  "method": "engle_granger",
  "test_statistic": -4.23,
  "p_value": 0.001,
  "critical_values": {"1%": -3.96, "5%": -3.41, "10%": -3.13},
  "is_cointegrated": true,
  "hedge_ratio": 1.23,
  "interpretation": "Series are cointegrated (p=0.001). They share a long-run equilibrium relationship. Hedge ratio of 1.23 suggests 1 unit of X hedges 1.23 units of Y. Useful for pairs trading."
}
```

**Libraries**: Statsmodels (`coint`)

---

#### 4.9 `detect_anomalies`
**Purpose**: Detect anomalies/outliers in time series data.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to analyze |
| `method` | enum | No | `zscore`, `iqr`, `isolation_forest`, `rolling_zscore` |
| `threshold` | number | No | Detection threshold |
| `window` | number | No | Window for rolling methods (default: 20) |
| `contamination` | number | No | Expected anomaly proportion for isolation forest (default: 0.05) |

**Returns**:
```json
{
  "method": "rolling_zscore",
  "anomalies_detected": 15,
  "anomaly_indices": [45, 89, 156, ...],
  "anomaly_dates": ["2020-03-12", "2020-03-16", ...],
  "anomaly_values": [-0.12, 0.09, ...],
  "anomaly_column_created": "is_anomaly",
  "interpretation": "Detected 15 anomalies (1.5% of data). Concentration in March 2020 suggests market event impact. Largest anomaly: -12% on 2020-03-12."
}
```

**Libraries**: Scikit-learn (`IsolationForest`), SciPy, Pandas

---

#### 4.10 `difference_series`
**Purpose**: Apply differencing to achieve stationarity.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `column` | string | Yes | Column to difference |
| `order` | number | No | Differencing order (default: 1) |
| `seasonal` | number | No | Seasonal differencing period |
| `result_column` | string | No | Name for differenced series |

**Returns**:
```json
{
  "result_column": "close_diff",
  "order": 1,
  "original_length": 1000,
  "result_length": 999,
  "stationarity_after": {
    "adf_statistic": -15.6,
    "p_value": 0.0001,
    "is_stationary": true
  },
  "interpretation": "First-order differencing achieved stationarity (ADF p-value < 0.001). The differenced series represents period-over-period changes."
}
```

**Libraries**: Pandas (`diff()`)

---

### Category 5: Session Management Tools (4 Tools)

#### 5.1 `list_dataframes`
**Purpose**: List all DataFrames currently loaded in the session.

**Returns**:
```json
{
  "dataframes": [
    {"name": "prices", "shape": [1000, 15], "memory_mb": 0.12, "created_at": "2024-01-15T10:30:00Z"},
    {"name": "returns", "shape": [999, 5], "memory_mb": 0.04, "created_at": "2024-01-15T10:31:00Z"}
  ],
  "total_memory_mb": 0.16
}
```

---

#### 5.2 `preview_data`
**Purpose**: Preview rows from a DataFrame with pagination support.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `rows` | number | No | Number of rows (default: 10) |
| `position` | enum | No | `head` (default), `tail`, `sample` |
| `columns` | string[] | No | Specific columns to include |

**Returns**:
```json
{
  "name": "prices",
  "position": "head",
  "rows_returned": 10,
  "total_rows": 1000,
  "data": [
    {"date": "2020-01-02", "close": 150.23, "volume": 1234567},
    ...
  ]
}
```

---

#### 5.3 `drop_dataframe`
**Purpose**: Remove a DataFrame from the session to free memory.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |

**Returns**:
```json
{
  "dropped": "prices",
  "memory_freed_mb": 0.12
}
```

---

#### 5.4 `export_data`
**Purpose**: Export a DataFrame to a file.

**Parameters**:
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `name` | string | Yes | DataFrame identifier |
| `path` | string | Yes | Output file path |
| `format` | enum | No | `csv` (default), `excel`, `parquet`, `json` |
| `columns` | string[] | No | Specific columns to export |

**Returns**:
```json
{
  "exported_to": "/path/to/output.csv",
  "format": "csv",
  "rows": 1000,
  "columns": 15,
  "file_size_mb": 0.25
}
```

---

## Tool Metadata Schema

Each tool is exposed to agents with comprehensive metadata:

```typescript
interface ToolDefinition {
  name: string;                    // Unique identifier (e.g., "compute_correlation_matrix")
  description: string;             // What the tool does
  category: string;                // Grouping (e.g., "statistics")
  parameters: JSONSchema;          // Input parameter schema
  returns: JSONSchema;             // Output schema
  library_dependencies: string[];  // ["pandas", "scipy.stats"]
  example_usage: string;           // Sample invocation
  related_tools: string[];         // Suggested follow-up tools
  considerations: string[];        // When to use/not use
}
```

---

## Error Handling Strategy

All tools follow a consistent error response format:

```json
{
  "success": false,
  "error": {
    "code": "DATAFRAME_NOT_FOUND",
    "message": "DataFrame 'prices' not found in session",
    "suggestion": "Use list_dataframes to see available DataFrames, or load_data to create one"
  }
}
```

### Error Codes

| Code | Description |
|------|-------------|
| `DATAFRAME_NOT_FOUND` | Referenced DataFrame doesn't exist |
| `COLUMN_NOT_FOUND` | Specified column doesn't exist in DataFrame |
| `INVALID_PARAMETER` | Parameter value out of range or wrong type |
| `INSUFFICIENT_DATA` | Not enough data points for the operation |
| `COMPUTATION_ERROR` | Statistical/numerical computation failed |
| `FILE_NOT_FOUND` | Input file doesn't exist |
| `FILE_FORMAT_ERROR` | Cannot parse file in expected format |
| `MEMORY_LIMIT` | Operation would exceed memory limits |

---

## Response Size Management

To prevent context overflow, tools implement response size limits:

1. **DataFrame previews**: Limited to 50 rows by default
2. **Correlation matrices**: Truncated for >50 columns with summary
3. **Plot outputs**: Base64 images with configurable resolution
4. **Large result sets**: Pagination with `offset`/`limit` parameters
5. **Profile reports**: Condensed JSON format with expandable details

---

## Security Considerations

1. **Path Sanitization**: All file paths validated against allowed directories
2. **Memory Limits**: Session memory capped (configurable, default 1GB)
3. **Execution Timeouts**: Long-running operations have configurable timeouts
4. **No Arbitrary Code**: No `eval()` or arbitrary Python execution
5. **Input Validation**: All parameters validated against JSON schemas

---

## Cross-LLM Compatibility

The server is designed for maximum compatibility across:
- **Claude Desktop / Claude Code**: Primary target, tested extensively
- **Cursor**: IDE integration with developer-focused workflows  
- **OpenAI Agents SDK**: Function calling compatibility
- **Google Gemini ADK**: MCP integration support

Tool descriptions are written to be clear and unambiguous regardless of which LLM interprets them.
