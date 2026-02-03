import { describe, expect, it } from 'vitest';
import { toolRegistry } from '../../src/tools/index.js';

describe('ToolRegistry', () => {
  it('exposes MCP tool definitions for registered tools', () => {
    const tools = toolRegistry.getMCPTools();
    const names = tools.map((t: any) => t.name);
    expect(names).toContain('load_data');
    expect(names).toContain('get_data_info');
    expect(names).toContain('summarize_statistics');
    expect(names).toContain('correlation_significance');
    expect(names).toContain('test_stationarity');
    expect(names).toContain('list_dataframes');

    // Additional tools
    expect(names).toContain('compute_performance_metrics');
    expect(names).toContain('analyze_distribution');
    expect(names).toContain('fit_garch_model');
    expect(names).toContain('compute_garch_var');
    expect(names).toContain('compute_hurst_exponent');
    expect(names).toContain('fit_hidden_markov_model');
    expect(names).toContain('fit_markov_switching_regression');
    expect(names).toContain('detect_change_points');
    expect(names).toContain('discover_causal_graph');
    expect(names).toContain('test_granger_causality');
    expect(names).toContain('compute_nonlinear_dependencies');
    expect(names).toContain('compute_factor_exposures');
    expect(names).toContain('analyze_factor_performance');
    expect(names).toContain('create_purged_cv_splits');
    expect(names).toContain('evaluate_model_with_purged_cv');
    expect(names).toContain('fit_temporal_fusion_transformer');
    expect(names).toContain('fit_nbeats');
  });

  it('fails input validation before executing tool when params are invalid', async () => {
    // Missing required `source` for load_data should fail zod parse (no python execution required)
    await expect(
      toolRegistry.executeTool(
        'load_data',
        { name: 'prices' },
        { registry: {} as any, executor: {} as any, logger: {} as any }
      )
    ).rejects.toBeTruthy();
  });
});

