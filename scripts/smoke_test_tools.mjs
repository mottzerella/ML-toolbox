import { spawn } from 'child_process';

const nodePath = process.env.NODE || '/opt/homebrew/bin/node';
const serverEntry = process.env.SERVER_ENTRY || '/Users/mottzerella/Documents/MCP-servers/ML-toolbox/dist/index.js';

function send(stdin, msg) {
  stdin.write(JSON.stringify(msg) + '\n');
}

function makeMinimalArgs(toolName) {
  // Provide args that pass zod and force Python execution where possible.
  switch (toolName) {
    case 'load_data':
      return null; // requires a real absolute CSV path; skip in smoke test
    case 'get_data_info':
    case 'compute_correlation_matrix':
    case 'summarize_statistics':
    case 'profile_dataset':
      return { name: 'missing_df' };
    case 'clean_missing_values':
      return { name: 'missing_df', strategy: 'fill_forward' };
    case 'handle_outliers':
      return { name: 'missing_df', method: 'zscore' };
    case 'transform_columns':
      return { name: 'missing_df', transformations: [{ column: 'x', operation: 'standardize' }] };
    case 'compute_returns':
      return { name: 'missing_df', price_column: 'close' };
    case 'compute_rolling_stats':
      return { name: 'missing_df', column: 'close', window: 20, statistics: ['mean'] };
    case 'filter_data':
      return { name: 'missing_df', conditions: [] };
    case 'value_counts':
      return { name: 'missing_df', column: 'x' };
    case 'plot_distribution':
    case 'plot_boxplot':
    case 'plot_scatter':
    case 'plot_correlation_heatmap':
    case 'plot_time_series':
      // Will error on missing df/columns, but should hit Python import path.
      if (toolName === 'plot_scatter') return { name: 'missing_df', x_column: 'x', y_column: 'y' };
      if (toolName === 'plot_boxplot') return { name: 'missing_df', columns: ['x'] };
      if (toolName === 'plot_time_series') return { name: 'missing_df', value_columns: ['x'] };
      return { name: 'missing_df', column: 'x' };
    case 'correlation_significance':
      return { name: 'missing_df', column_x: 'x', column_y: 'y' };
    case 't_test':
      return { name: 'missing_df', test_type: 'one_sample', column: 'x', population_mean: 0 };
    case 'anova':
      return { name: 'missing_df', value_column: 'x', group_column: 'g' };
    case 'chi_square_test':
      return { name: 'missing_df', column_x: 'x', column_y: 'y' };
    case 'compute_covariance':
      return { name: 'missing_df' };
    case 'feature_importance':
      return { name: 'missing_df', target_column: 'y' };
    case 'cluster_analysis':
      return { name: 'missing_df', columns: ['x', 'y'] };
    case 'pca_analysis':
      return { name: 'missing_df', columns: ['x', 'y'] };
    case 'test_stationarity':
    case 'seasonal_decompose':
    case 'plot_acf_pacf':
    case 'fit_arima':
    case 'difference_series':
      return { name: 'missing_df', column: 'x' };
    case 'fit_prophet':
      return { name: 'missing_df', date_column: 'date', value_column: 'x', forecast_periods: 10 };
    case 'compute_volatility':
      return { name: 'missing_df', column: 'x' };
    case 'compute_rolling_correlation':
      return { name: 'missing_df', column_x: 'x', column_y: 'y', window: 10 };
    case 'test_cointegration':
      return { name: 'missing_df', column_x: 'x', column_y: 'y' };
    case 'detect_anomalies':
      return { name: 'missing_df', column: 'x' };
    case 'list_dataframes':
      return {};
    case 'preview_data':
      return { name: 'missing_df' };
    case 'drop_dataframe':
      return { name: 'missing_df' };
    case 'export_data':
      return { name: 'missing_df', path: '/tmp/ml_toolbox_export.csv', allowed_dirs: ['/tmp'] };
    case 'compute_performance_metrics':
      return { dataframe_name: 'missing_df', returns_column: 'x' };
    case 'analyze_distribution':
      return { dataframe_name: 'missing_df', column: 'x' };
    case 'fit_garch_model':
      return { dataframe_name: 'missing_df', returns_column: 'x' };
    case 'compute_garch_var':
      return { dataframe_name: 'missing_df', returns_column: 'x' };
    case 'compute_hurst_exponent':
      return { dataframe_name: 'missing_df', column: 'x' };
    case 'fit_hidden_markov_model':
      return { dataframe_name: 'missing_df', columns: ['x', 'y'] };
    case 'fit_markov_switching_regression':
      return { dataframe_name: 'missing_df', dependent_column: 'y', independent_columns: ['x'] };
    case 'detect_change_points':
      return { dataframe_name: 'missing_df', column: 'x' };
    case 'discover_causal_graph':
      return { dataframe_name: 'missing_df', columns: ['x', 'y'], max_lag: 2 };
    case 'test_granger_causality':
      return { dataframe_name: 'missing_df', cause_column: 'x', effect_column: 'y', max_lag: 2 };
    case 'compute_nonlinear_dependencies':
      return { dataframe_name: 'missing_df', columns: ['x', 'y'] };
    case 'compute_factor_exposures':
      return { dataframe_name: 'missing_df', returns_column: 'x', factors_dataframe: 'missing_factors' };
    case 'analyze_factor_performance':
      return { factor_dataframe: 'missing_factor', prices_dataframe: 'missing_prices', factor_column: 'factor' };
    case 'create_purged_cv_splits':
      return { dataframe_name: 'missing_df' };
    case 'evaluate_model_with_purged_cv':
      return {
        dataframe_name: 'missing_df',
        feature_columns: ['x', 'y'],
        target_column: 'target',
        model_type: 'random_forest'
      };
    case 'fit_temporal_fusion_transformer':
      // Skip deep learning tools unless explicitly enabled.
      return process.env.ENABLE_DEEP_LEARNING_TOOLS === '1'
        ? { dataframe_name: 'missing_df', target_column: 'y', time_column: 't' }
        : null;
    case 'fit_nbeats':
      return process.env.ENABLE_DEEP_LEARNING_TOOLS === '1' ? { dataframe_name: 'missing_df', target_column: 'y' } : null;
    default:
      return null;
  }
}

async function main() {
  const server = spawn(nodePath, [serverEntry, '--transport=stdio'], {
    env: { ...process.env, LOG_LEVEL: 'error' },
    stdio: ['pipe', 'pipe', 'pipe']
  });

  let nextId = 1;
  const pending = new Map();
  const results = [];

  server.stdout.setEncoding('utf8');
  server.stderr.setEncoding('utf8');

  server.stderr.on('data', (d) => process.stderr.write(d));

  server.stdout.on('data', (chunk) => {
    const lines = chunk.split('\n').filter(Boolean);
    for (const line of lines) {
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        continue;
      }
      if (msg.id && pending.has(msg.id)) {
        const { toolName } = pending.get(msg.id);
        pending.delete(msg.id);
        results.push({ toolName, msg });
      }
    }
  });

  // List tools
  const listId = nextId++;
  pending.set(listId, { toolName: 'tools/list' });
  send(server.stdin, { jsonrpc: '2.0', id: listId, method: 'tools/list', params: {} });

  // Wait for tool list
  await new Promise((r) => setTimeout(r, 500));

  const listResult = results.find((r) => r.toolName === 'tools/list')?.msg?.result;
  const tools = listResult?.tools || [];

  for (const tool of tools) {
    const toolName = tool.name;
    const args = makeMinimalArgs(toolName);
    if (args === null) {
      results.push({ toolName, skipped: true });
      continue;
    }
    const id = nextId++;
    pending.set(id, { toolName });
    send(server.stdin, { jsonrpc: '2.0', id, method: 'tools/call', params: { name: toolName, arguments: args } });
  }

  // Collect responses
  await new Promise((r) => setTimeout(r, 1500));
  server.kill('SIGTERM');

  // Report
  let ok = 0;
  let skipped = 0;
  let failed = 0;
  let numpyErrors = 0;

  for (const r of results) {
    if (r.toolName === 'tools/list') continue;
    if (r.skipped) {
      skipped++;
      continue;
    }
    const msg = r.msg;
    if (!msg) {
      failed++;
      console.log(`[no_response] ${r.toolName}`);
      continue;
    }

    if (msg.error) {
      failed++;
      const errText = JSON.stringify(msg.error);
      if (errText.includes('No module named') && errText.includes('numpy')) numpyErrors++;
      console.log(`[error] ${r.toolName} ${errText}`);
      continue;
    }

    // tools/call returns {result:{content:[{text:"..."}]}} where content text may include error JSON
    const contentText = msg.result?.content?.[0]?.text ?? '';
    if (contentText.includes('No module named') && contentText.includes('numpy')) {
      numpyErrors++;
      failed++;
      console.log(`[numpy_error] ${r.toolName} ${contentText}`);
      continue;
    }

    ok++;
  }

  console.log(`ok=${ok} skipped=${skipped} failed=${failed} numpyErrors=${numpyErrors}`);
  process.exit(numpyErrors > 0 ? 2 : failed > 0 ? 1 : 0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

