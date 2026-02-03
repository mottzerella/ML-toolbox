# Additional Tools for ML Analysis MCP Server

## Overview

This document specifies **11 additional tool categories** to extend the ML Analysis MCP Server for advanced financial analysis and time-series relationship discovery. These tools complement the existing 39 tools by addressing critical gaps in risk metrics, volatility modeling, regime detection, causality analysis, and deep learning.

**Design Philosophy:**
- Each tool does one thing well
- Descriptions are concise and unambiguous
- No statistical theory in descriptions (LLMs already know this)
- Focus on inputs, outputs, and when to use

---

## Tool Category 1: Risk-Adjusted Performance Metrics

**Library:** `quantstats` (primary), with interpretation layer

### Tool: `compute_performance_metrics`

```yaml
name: compute_performance_metrics
description: |
  Compute risk-adjusted performance metrics for a returns series. 
  Returns Sharpe, Sortino, Calmar, max drawdown, VaR, CVaR, and 20+ other metrics.
  Use after computing returns to evaluate strategy or asset performance.

parameters:
  dataframe_name:
    type: string
    required: true
    description: DataFrame containing returns data
  returns_column:
    type: string
    required: true
    description: Column with returns (daily returns preferred)
  benchmark_column:
    type: string
    required: false
    description: Optional benchmark returns for relative metrics (alpha, beta, information ratio)
  risk_free_rate:
    type: number
    required: false
    default: 0.0
    description: Annual risk-free rate for Sharpe/Sortino calculations
  periods_per_year:
    type: integer
    required: false
    default: 252
    description: Trading periods per year (252 for daily, 52 for weekly)
  metrics:
    type: array
    required: false
    default: ["all"]
    description: |
      Specific metrics to compute. Options: "all", or array of:
      sharpe, sortino, calmar, omega, max_drawdown, avg_drawdown, 
      drawdown_duration, var, cvar, volatility, skewness, kurtosis,
      tail_ratio, gain_to_pain, profit_factor, win_rate, best, worst,
      avg_return, avg_win, avg_loss, kelly_criterion, 
      alpha, beta, information_ratio, treynor_ratio
  var_confidence:
    type: number
    required: false
    default: 0.95
    description: Confidence level for VaR/CVaR (0.95 or 0.99)

returns:
  metrics:
    type: object
    description: Dictionary of computed metrics with values
  interpretation:
    type: object
    description: Plain-language assessment of each metric
  warnings:
    type: array
    description: Data quality issues (insufficient samples, outliers detected)
```

**Implementation Notes:**
- Uses `quantstats.stats` for metric computation
- Interpretation layer adds context (e.g., "Sharpe of 1.5 indicates strong risk-adjusted returns")
- Handles edge cases: insufficient data, constant returns, missing values

---

## Tool Category 2: Distribution Shape Analysis

**Library:** `scipy.stats`

### Tool: `analyze_distribution`

```yaml
name: analyze_distribution
description: |
  Analyze the statistical distribution of a series. Returns skewness, kurtosis, 
  normality tests, tail ratios, and fits to common distributions.
  Use to understand return characteristics before applying parametric models.

parameters:
  dataframe_name:
    type: string
    required: true
  column:
    type: string
    required: true
    description: Column to analyze
  fit_distributions:
    type: boolean
    required: false
    default: true
    description: Whether to fit and compare standard distributions (normal, t, skewed-t)
  tail_percentiles:
    type: array
    required: false
    default: [1, 5, 95, 99]
    description: Percentiles for tail analysis

returns:
  moments:
    mean: number
    std: number
    skewness: number
    excess_kurtosis: number
  normality_tests:
    jarque_bera:
      statistic: number
      pvalue: number
      is_normal: boolean
    shapiro_wilk:
      statistic: number
      pvalue: number
  tail_analysis:
    left_tail_ratio: number  # ratio of extreme left tail to normal
    right_tail_ratio: number
    percentiles: object
  distribution_fits:
    - name: string
      params: object
      aic: number
      ks_statistic: number
  interpretation:
    type: string
    description: Summary of distribution characteristics and implications
```

**Implementation Notes:**
- Skewness < 0 indicates left tail (common in equity returns)
- Excess kurtosis > 0 indicates fat tails
- Uses AIC for distribution comparison

---

## Tool Category 3: GARCH Volatility Modeling

**Library:** `arch`

### Tool: `fit_garch_model`

```yaml
name: fit_garch_model
description: |
  Fit GARCH-family models for conditional volatility estimation.
  Returns fitted parameters, volatility forecasts, and model diagnostics.
  Use when volatility clustering is present (high vol follows high vol).

parameters:
  dataframe_name:
    type: string
    required: true
  returns_column:
    type: string
    required: true
    description: Column with returns (not prices)
  model_type:
    type: string
    required: false
    default: "GARCH"
    enum: ["GARCH", "EGARCH", "GJR-GARCH", "TGARCH"]
    description: |
      GARCH: symmetric volatility response
      EGARCH: allows negative coefficients, log specification
      GJR-GARCH: asymmetric response (leverage effect)
      TGARCH: threshold GARCH
  p:
    type: integer
    required: false
    default: 1
    description: GARCH lag order
  q:
    type: integer
    required: false
    default: 1
    description: ARCH lag order
  mean_model:
    type: string
    required: false
    default: "Constant"
    enum: ["Zero", "Constant", "AR"]
    description: Mean model specification
  distribution:
    type: string
    required: false
    default: "normal"
    enum: ["normal", "t", "skewt", "ged"]
    description: Error distribution assumption
  forecast_horizon:
    type: integer
    required: false
    default: 5
    description: Number of periods to forecast

returns:
  parameters:
    omega: number  # constant
    alpha: array   # ARCH coefficients
    beta: array    # GARCH coefficients
    gamma: array   # asymmetry coefficients (if applicable)
    nu: number     # degrees of freedom (if t-dist)
  diagnostics:
    aic: number
    bic: number
    log_likelihood: number
    persistence: number  # sum of alpha + beta
    half_life: number    # volatility shock half-life in periods
  conditional_volatility:
    type: array
    description: Fitted conditional volatility series
  forecasts:
    volatility: array
    variance: array
    confidence_intervals: object
  interpretation:
    type: string
    description: Model assessment and persistence analysis
```

### Tool: `compute_garch_var`

```yaml
name: compute_garch_var
description: |
  Compute Value-at-Risk using GARCH-based volatility forecasts.
  More accurate than historical VaR when volatility is time-varying.

parameters:
  dataframe_name:
    type: string
    required: true
  returns_column:
    type: string
    required: true
  confidence_levels:
    type: array
    required: false
    default: [0.95, 0.99]
  garch_model:
    type: string
    required: false
    default: "GJR-GARCH"
  horizon:
    type: integer
    required: false
    default: 1
    description: VaR horizon in periods

returns:
  var:
    type: object
    description: VaR at each confidence level
  cvar:
    type: object
    description: Conditional VaR (Expected Shortfall) at each level
  current_volatility:
    type: number
    description: Latest conditional volatility estimate
  volatility_regime:
    type: string
    description: "low", "normal", or "high" based on historical percentile
```

---

## Tool Category 4: Hurst Exponent & Memory Analysis

**Library:** `hurst`

### Tool: `compute_hurst_exponent`

```yaml
name: compute_hurst_exponent
description: |
  Compute Hurst exponent to characterize time series memory.
  H ≈ 0.5: random walk (no memory)
  H > 0.5: trending/persistent (momentum)
  H < 0.5: mean-reverting (anti-persistent)
  Use to inform strategy type selection.

parameters:
  dataframe_name:
    type: string
    required: true
  column:
    type: string
    required: true
  method:
    type: string
    required: false
    default: "rs"
    enum: ["rs", "dma", "dsod"]
    description: |
      rs: Rescaled range (classic)
      dma: Detrended moving average
      dsod: Discrete second-order derivative
  min_window:
    type: integer
    required: false
    default: 10
  max_window:
    type: integer
    required: false
    default: null
    description: Defaults to N/4

returns:
  hurst_exponent:
    type: number
    description: Estimated H value
  confidence_interval:
    type: array
    description: 95% CI for estimate
  regime:
    type: string
    enum: ["mean_reverting", "random_walk", "trending"]
  interpretation:
    type: string
    description: Strategy implications based on H value
```

---

## Tool Category 5: Regime Detection

**Library:** `hmmlearn`, `statsmodels.tsa.regime_switching`

### Tool: `fit_hidden_markov_model`

```yaml
name: fit_hidden_markov_model
description: |
  Fit Hidden Markov Model to detect latent market regimes.
  Learns regime transition probabilities and emission parameters.
  Use for regime-aware analysis or conditional strategy logic.

parameters:
  dataframe_name:
    type: string
    required: true
  columns:
    type: array
    required: true
    description: Columns to use as observed emissions (e.g., returns, volatility)
  n_states:
    type: integer
    required: false
    default: 2
    description: Number of hidden states (2-4 typical)
  covariance_type:
    type: string
    required: false
    default: "full"
    enum: ["spherical", "diag", "full", "tied"]
  n_iter:
    type: integer
    required: false
    default: 100
    description: Maximum EM iterations
  select_states:
    type: boolean
    required: false
    default: false
    description: If true, automatically select optimal n_states using BIC

returns:
  n_states:
    type: integer
  state_means:
    type: array
    description: Mean emission for each state
  state_covariances:
    type: array
  transition_matrix:
    type: array
    description: State transition probabilities [i,j] = P(state_j | state_i)
  stationary_distribution:
    type: array
    description: Long-run probability of each state
  state_sequence:
    type: array
    description: Most likely state at each time point (Viterbi)
  state_probabilities:
    type: array
    description: Probability of each state at each time point
  current_state:
    type: integer
    description: Most recent state
  model_selection:
    aic: number
    bic: number
  interpretation:
    type: object
    description: Regime labels and characteristics
```

### Tool: `fit_markov_switching_regression`

```yaml
name: fit_markov_switching_regression
description: |
  Fit Markov-switching regression with regime-dependent parameters.
  Each regime can have different mean and/or variance.
  Use when relationships change across market conditions.

parameters:
  dataframe_name:
    type: string
    required: true
  dependent_column:
    type: string
    required: true
  independent_columns:
    type: array
    required: false
    default: []
    description: Empty for autoregressive specification
  n_regimes:
    type: integer
    required: false
    default: 2
  switching_variance:
    type: boolean
    required: false
    default: true
    description: Whether variance differs across regimes
  ar_order:
    type: integer
    required: false
    default: 0
    description: Autoregressive order within each regime

returns:
  regime_parameters:
    type: array
    description: Coefficients for each regime
  regime_variances:
    type: array
  transition_matrix:
    type: array
  smoothed_probabilities:
    type: array
    description: P(regime | all data) at each time
  expected_durations:
    type: array
    description: Expected duration in each regime (periods)
  diagnostics:
    log_likelihood: number
    aic: number
    bic: number
```

---

## Tool Category 6: Change-Point Detection

**Library:** `ruptures`

### Tool: `detect_change_points`

```yaml
name: detect_change_points
description: |
  Detect structural breaks in time series using PELT algorithm.
  Identifies exact timestamps where statistical properties change.
  Use to find regime boundaries or detect anomalous periods.

parameters:
  dataframe_name:
    type: string
    required: true
  column:
    type: string
    required: true
  method:
    type: string
    required: false
    default: "pelt"
    enum: ["pelt", "binseg", "bottomup", "window"]
    description: |
      pelt: Pruned Exact Linear Time (recommended, finds optimal segmentation)
      binseg: Binary segmentation (faster, approximate)
      bottomup: Bottom-up segmentation
      window: Sliding window
  cost_function:
    type: string
    required: false
    default: "rbf"
    enum: ["l1", "l2", "rbf", "normal", "ar"]
    description: |
      l1/l2: Mean shift detection
      rbf: General distributional change
      normal: Mean and variance changes
      ar: Changes in autoregressive structure
  penalty:
    type: string
    required: false
    default: "bic"
    enum: ["bic", "aic", "manual"]
    description: Penalty for number of change points
  manual_penalty:
    type: number
    required: false
    description: Manual penalty value if penalty="manual"
  min_segment_length:
    type: integer
    required: false
    default: 5
    description: Minimum observations between change points
  n_change_points:
    type: integer
    required: false
    description: If set, find exactly this many change points

returns:
  change_points:
    type: array
    description: Indices of detected change points
  change_point_dates:
    type: array
    description: Timestamps of change points (if datetime index)
  n_segments:
    type: integer
  segment_statistics:
    type: array
    description: Mean, std, duration for each segment
  confidence:
    type: array
    description: Confidence score for each change point
```

---

## Tool Category 7: Causal Discovery

**Library:** `tigramite`

### Tool: `discover_causal_graph`

```yaml
name: discover_causal_graph
description: |
  Discover causal relationships between time series using PCMCI algorithm.
  Returns directed causal graph with lag structure and effect sizes.
  Use to find which variables causally influence others vs. mere correlation.

parameters:
  dataframe_name:
    type: string
    required: true
  columns:
    type: array
    required: true
    description: Columns to include in causal analysis
  max_lag:
    type: integer
    required: false
    default: 5
    description: Maximum time lag to consider
  algorithm:
    type: string
    required: false
    default: "pcmci"
    enum: ["pcmci", "pcmci_plus", "lpcmci"]
    description: |
      pcmci: Standard lagged causal discovery
      pcmci_plus: Also finds contemporaneous links
      lpcmci: Allows for latent confounders
  independence_test:
    type: string
    required: false
    default: "parcorr"
    enum: ["parcorr", "gpdc", "cmiknn"]
    description: |
      parcorr: Partial correlation (linear, fast)
      gpdc: Gaussian process + distance correlation (nonlinear)
      cmiknn: Conditional mutual information (nonlinear, slower)
  significance_level:
    type: number
    required: false
    default: 0.05
  fdr_correction:
    type: boolean
    required: false
    default: true
    description: Apply false discovery rate correction

returns:
  causal_graph:
    type: object
    description: |
      Dictionary mapping each variable to its causal parents:
      {target: [(source, lag, strength, pvalue), ...]}
  adjacency_matrix:
    type: array
    description: N x N x (max_lag+1) array of causal strengths
  significant_links:
    type: array
    description: List of significant causal links
  autocorrelations:
    type: object
    description: Self-links for each variable
  graph_summary:
    type: string
    description: Human-readable summary of causal structure
  visualization_data:
    type: object
    description: Data for plotting causal graph
```

### Tool: `test_granger_causality`

```yaml
name: test_granger_causality
description: |
  Test Granger causality between two time series.
  Tests whether X's history improves prediction of Y beyond Y's own history.
  Simpler than PCMCI but assumes linear relationships.

parameters:
  dataframe_name:
    type: string
    required: true
  cause_column:
    type: string
    required: true
    description: Potential cause variable
  effect_column:
    type: string
    required: true
    description: Potential effect variable
  max_lag:
    type: integer
    required: false
    default: 5
  test:
    type: string
    required: false
    default: "ssr_ftest"
    enum: ["ssr_ftest", "ssr_chi2test", "lrtest", "params_ftest"]

returns:
  granger_results:
    type: object
    description: Test results for each lag
  optimal_lag:
    type: integer
    description: Lag with strongest evidence
  is_causal:
    type: boolean
    description: Whether null hypothesis rejected at any lag
  bidirectional:
    type: object
    description: Results for reverse direction test
  interpretation:
    type: string
```

---

## Tool Category 8: Non-Linear Dependency Analysis

**Library:** `dcor`, `sklearn.feature_selection`

### Tool: `compute_nonlinear_dependencies`

```yaml
name: compute_nonlinear_dependencies
description: |
  Compute non-linear dependency measures between variables.
  Distance correlation detects any dependence (not just linear).
  Mutual information quantifies shared information.
  Use when Pearson correlation shows weak relationship but you suspect non-linear effects.

parameters:
  dataframe_name:
    type: string
    required: true
  columns:
    type: array
    required: false
    description: Columns to analyze (default: all numeric)
  measures:
    type: array
    required: false
    default: ["distance_correlation", "mutual_information"]
    description: |
      distance_correlation: Zero iff independent (detects any dependence)
      mutual_information: Information shared between variables
      mic: Maximal information coefficient (equitability property)
  test_independence:
    type: boolean
    required: false
    default: true
    description: Run statistical test for independence
  n_permutations:
    type: integer
    required: false
    default: 500
    description: Permutations for independence test

returns:
  distance_correlation_matrix:
    type: array
    description: NxN matrix of distance correlations
  mutual_information_matrix:
    type: array
    description: NxN matrix of mutual information values
  independence_tests:
    type: object
    description: P-values for independence hypothesis
  pearson_comparison:
    type: object
    description: |
      Pairs where distance_corr >> pearson_corr 
      (indicates non-linear relationship)
  interpretation:
    type: string
    description: Summary of non-linear relationships found
```

---

## Tool Category 9: Cross-Sectional & Factor Analysis

**Library:** `statsmodels`, `alphalens-reloaded`

### Tool: `compute_factor_exposures`

```yaml
name: compute_factor_exposures
description: |
  Compute asset exposures to standard risk factors (Fama-French style).
  Returns factor loadings (betas), alpha, and R-squared.
  Use to understand what drives returns and decompose performance.

parameters:
  dataframe_name:
    type: string
    required: true
  returns_column:
    type: string
    required: true
    description: Asset or portfolio returns
  factors_dataframe:
    type: string
    required: false
    description: DataFrame with factor returns. If not provided, uses built-in FF factors.
  factor_columns:
    type: array
    required: false
    description: Which factors to include
  model:
    type: string
    required: false
    default: "ff3"
    enum: ["capm", "ff3", "ff5", "custom"]
    description: |
      capm: Market only
      ff3: Market, SMB, HML
      ff5: Market, SMB, HML, RMW, CMA
      custom: Use provided factors
  rolling_window:
    type: integer
    required: false
    description: If set, compute rolling factor exposures

returns:
  factor_loadings:
    type: object
    description: Beta coefficients for each factor
  alpha:
    value: number
    annualized: number
    pvalue: number
    significant: boolean
  r_squared:
    type: number
    description: Proportion of variance explained by factors
  factor_contributions:
    type: object
    description: Average return contribution from each factor
  residual_volatility:
    type: number
    description: Idiosyncratic risk after factoring out exposures
  rolling_exposures:
    type: object
    description: Time series of factor loadings (if rolling_window set)
  interpretation:
    type: string
```

### Tool: `analyze_factor_performance`

```yaml
name: analyze_factor_performance
description: |
  Analyze predictive power of a cross-sectional factor.
  Computes information coefficient, quantile returns, and turnover.
  Use to evaluate whether a factor predicts future returns.

parameters:
  factor_dataframe:
    type: string
    required: true
    description: DataFrame with factor values (MultiIndex: date, asset)
  prices_dataframe:
    type: string
    required: true
    description: DataFrame with asset prices (columns: assets)
  factor_column:
    type: string
    required: true
  quantiles:
    type: integer
    required: false
    default: 5
    description: Number of quantile buckets
  periods:
    type: array
    required: false
    default: [1, 5, 21]
    description: Forward return periods to analyze
  groupby_column:
    type: string
    required: false
    description: Optional grouping (e.g., sector) for group-neutral analysis

returns:
  information_coefficient:
    mean_ic: number
    ic_std: number
    ic_t_stat: number
    ic_pvalue: number
    ic_time_series: array
  quantile_returns:
    type: object
    description: Mean return for each quantile and period
  factor_weighted_returns:
    type: object
    description: Long-short portfolio returns
  turnover:
    mean_turnover: number
    turnover_by_quantile: object
  autocorrelation:
    type: number
    description: Factor value autocorrelation (persistence)
  interpretation:
    type: string
    description: Assessment of factor quality and tradability
```

---

## Tool Category 10: Time-Series Cross-Validation

**Library:** `skfolio.model_selection` or custom implementation

### Tool: `create_purged_cv_splits`

```yaml
name: create_purged_cv_splits
description: |
  Generate train/test splits for time series that prevent data leakage.
  Purges overlapping samples and adds embargo gap after test sets.
  Use before any ML model training on financial time series.

parameters:
  dataframe_name:
    type: string
    required: true
  n_splits:
    type: integer
    required: false
    default: 5
  method:
    type: string
    required: false
    default: "purged_kfold"
    enum: ["purged_kfold", "combinatorial_purged", "walk_forward"]
    description: |
      purged_kfold: K-fold with purging and embargo
      combinatorial_purged: Multiple test paths (de Prado CPCV)
      walk_forward: Expanding window
  purge_window:
    type: integer
    required: false
    default: 0
    description: Samples to remove before test set (label overlap)
  embargo_pct:
    type: number
    required: false
    default: 0.01
    description: Fraction of data to embargo after test set
  test_size:
    type: number
    required: false
    default: 0.2
    description: Fraction of data for test (walk_forward only)

returns:
  splits:
    type: array
    description: |
      List of (train_indices, test_indices) tuples.
      For combinatorial_purged, test_indices is list of arrays.
  n_paths:
    type: integer
    description: Number of unique backtest paths (combinatorial only)
  effective_train_size:
    type: array
    description: Training set size after purging for each split
  visualization_data:
    type: object
    description: Data for plotting split structure
```

### Tool: `evaluate_model_with_purged_cv`

```yaml
name: evaluate_model_with_purged_cv
description: |
  Evaluate ML model using purged cross-validation.
  Returns distribution of performance metrics across splits.
  Use to get realistic out-of-sample performance estimates.

parameters:
  dataframe_name:
    type: string
    required: true
  feature_columns:
    type: array
    required: true
  target_column:
    type: string
    required: true
  model_type:
    type: string
    required: true
    enum: ["random_forest", "xgboost", "lightgbm", "ridge", "lasso"]
  model_params:
    type: object
    required: false
    description: Model hyperparameters
  cv_method:
    type: string
    required: false
    default: "purged_kfold"
  n_splits:
    type: integer
    required: false
    default: 5
  scoring:
    type: array
    required: false
    default: ["accuracy", "precision", "recall", "f1"]
    description: Metrics to compute

returns:
  scores:
    type: object
    description: Mean and std of each metric across splits
  score_distributions:
    type: object
    description: Full distribution of scores for each metric
  feature_importances:
    mean: object
    std: object
  overfitting_metrics:
    train_test_gap: number
    probability_of_overfit: number
  per_split_results:
    type: array
    description: Detailed results for each split
```

---

## Tool Category 11: Deep Learning for Time Series

**Library:** `pytorch-forecasting`

### Tool: `fit_temporal_fusion_transformer`

```yaml
name: fit_temporal_fusion_transformer
description: |
  Fit Temporal Fusion Transformer for multi-horizon forecasting.
  Handles static metadata, known future inputs, and time-varying features.
  Returns forecasts with prediction intervals and feature importance.

parameters:
  dataframe_name:
    type: string
    required: true
  target_column:
    type: string
    required: true
  time_column:
    type: string
    required: true
    description: Column with time index (integer or datetime)
  group_columns:
    type: array
    required: false
    default: []
    description: Columns identifying individual time series
  time_varying_known_columns:
    type: array
    required: false
    default: []
    description: Features known in advance (e.g., day of week, holidays)
  time_varying_unknown_columns:
    type: array
    required: false
    default: []
    description: Features only known up to present
  static_columns:
    type: array
    required: false
    default: []
    description: Time-invariant metadata
  max_encoder_length:
    type: integer
    required: false
    default: 30
    description: Lookback window size
  max_prediction_length:
    type: integer
    required: false
    default: 7
    description: Forecast horizon
  hidden_size:
    type: integer
    required: false
    default: 32
  attention_head_size:
    type: integer
    required: false
    default: 4
  dropout:
    type: number
    required: false
    default: 0.1
  learning_rate:
    type: number
    required: false
    default: 0.001
  max_epochs:
    type: integer
    required: false
    default: 50
  early_stopping_patience:
    type: integer
    required: false
    default: 5
  quantiles:
    type: array
    required: false
    default: [0.1, 0.5, 0.9]
    description: Prediction interval quantiles

returns:
  predictions:
    point_forecast: array
    lower_bound: array
    upper_bound: array
    quantile_forecasts: object
  feature_importance:
    encoder_importance: object
    decoder_importance: object
    static_importance: object
  attention_weights:
    type: object
    description: Temporal attention patterns
  training_metrics:
    train_loss: array
    val_loss: array
    best_epoch: integer
  model_path:
    type: string
    description: Path to saved model for inference
```

### Tool: `fit_nbeats`

```yaml
name: fit_nbeats
description: |
  Fit N-BEATS model for univariate time series forecasting.
  Interpretable architecture with trend and seasonality decomposition.
  Faster to train than TFT, good for single series.

parameters:
  dataframe_name:
    type: string
    required: true
  target_column:
    type: string
    required: true
  context_length:
    type: integer
    required: false
    default: 30
  prediction_length:
    type: integer
    required: false
    default: 7
  stack_types:
    type: array
    required: false
    default: ["trend", "seasonality", "generic"]
    description: Block types in each stack
  num_blocks:
    type: integer
    required: false
    default: 3
  num_layers:
    type: integer
    required: false
    default: 4
  layer_size:
    type: integer
    required: false
    default: 256
  max_epochs:
    type: integer
    required: false
    default: 50

returns:
  predictions:
    point_forecast: array
    confidence_intervals: object
  decomposition:
    trend: array
    seasonality: array
    residual: array
  training_metrics:
    train_loss: array
    val_loss: array
```

---

## Python Dependencies

Add to `requirements.txt`:

```
# Risk Metrics & Performance
quantstats>=0.0.62

# Volatility Modeling
arch>=6.0

# Memory Analysis
hurst>=0.0.5

# Regime Detection
hmmlearn>=0.3.0

# Change Point Detection
ruptures>=1.1.8

# Causal Discovery
tigramite>=5.2

# Non-Linear Dependencies
dcor>=0.6
minepy>=1.2.6  # optional, for MIC

# Factor Analysis
alphalens-reloaded>=0.4.5
linearmodels>=5.0  # for Fama-MacBeth

# Cross-Validation
skfolio>=0.3.0  # or implement custom

# Deep Learning
pytorch-forecasting>=1.0.0
lightning>=2.0.0
```

---

## Integration Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MCP Server (Node.js)                     │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐   │
│  │ Tool Router │ │ Session Mgr │ │ DataFrame Registry  │   │
│  └──────┬──────┘ └──────┬──────┘ └──────────┬──────────┘   │
│         │               │                    │              │
│         └───────────────┼────────────────────┘              │
│                         │                                   │
│              ┌──────────▼──────────┐                       │
│              │   Python Bridge     │                       │
│              │   (python-shell)    │                       │
│              └──────────┬──────────┘                       │
└─────────────────────────┼───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                  Python Executor                            │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                Handler Modules                        │  │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐    │  │
│  │  │ performance │ │  volatility │ │   regime    │    │  │
│  │  │  _metrics   │ │  _modeling  │ │ _detection  │    │  │
│  │  └─────────────┘ └─────────────┘ └─────────────┘    │  │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐    │  │
│  │  │  causality  │ │  nonlinear  │ │   factor    │    │  │
│  │  │  _analysis  │ │ _dependency │ │  _analysis  │    │  │
│  │  └─────────────┘ └─────────────┘ └─────────────┘    │  │
│  │  ┌─────────────┐ ┌─────────────┐                    │  │
│  │  │   cv_tools  │ │ deep_learn  │                    │  │
│  │  └─────────────┘ └─────────────┘                    │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Summary: 11 New Tool Categories, 17 Tools Total

| Category | Tools | Primary Library |
|----------|-------|-----------------|
| Performance Metrics | `compute_performance_metrics` | quantstats |
| Distribution Analysis | `analyze_distribution` | scipy.stats |
| GARCH Modeling | `fit_garch_model`, `compute_garch_var` | arch |
| Memory Analysis | `compute_hurst_exponent` | hurst |
| Regime Detection | `fit_hidden_markov_model`, `fit_markov_switching_regression` | hmmlearn, statsmodels |
| Change-Point | `detect_change_points` | ruptures |
| Causal Discovery | `discover_causal_graph`, `test_granger_causality` | tigramite, statsmodels |
| Non-Linear Dependencies | `compute_nonlinear_dependencies` | dcor, sklearn |
| Factor Analysis | `compute_factor_exposures`, `analyze_factor_performance` | statsmodels, alphalens |
| Cross-Validation | `create_purged_cv_splits`, `evaluate_model_with_purged_cv` | skfolio |
| Deep Learning | `fit_temporal_fusion_transformer`, `fit_nbeats` | pytorch-forecasting |

**Combined with original 39 tools: 56 total tools for comprehensive ML analysis.**
