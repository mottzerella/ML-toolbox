import { describe, expect, it } from 'vitest';
import path from 'path';
import fs from 'fs';

import { DataFrameRegistry } from '../../src/session/dataframe-registry.js';
import { PythonExecutor } from '../../src/bridge/python-executor.js';
import { toolRegistry } from '../../src/tools/index.js';

function makeLogger() {
  return {
    info: () => undefined,
    debug: () => undefined,
    error: () => undefined
  } as any;
}

describe('Integration workflow', () => {
  const fixturesDir = path.resolve(process.cwd(), 'tests/fixtures');
  const fixturePath = path.resolve(fixturesDir, 'sample_prices.csv');
  const hasFixture = fs.existsSync(fixturePath);

  it.runIf(hasFixture)(
    'runs: load_data → get_data_info → compute_returns → test_stationarity → compute_correlation_matrix',
    async () => {
    const fixturesDir = path.resolve(process.cwd(), 'tests/fixtures');
    const fixturePath = path.resolve(fixturesDir, 'sample_prices.csv');

    const config = {
      transport: 'stdio',
      httpPort: 3100,
      pythonPath: process.env.PYTHON_PATH || 'python3',
      maxSessionMemoryMB: 1024,
      plotOutputDir: '/tmp/mcp_plots',
      logLevel: 'error',
      pythonPoolSize: 1,
      executionTimeoutMs: 300000
    } as any;

    const logger = makeLogger();
    const registry = new DataFrameRegistry(config, logger);
    const executor = new PythonExecutor(config, logger);
    const context = { registry, executor, logger };

    // 1) Load data
    const loadResult = (await toolRegistry.executeTool(
      'load_data',
      {
        source: fixturePath,
        name: 'prices',
        parse_dates: ['date'],
        allowed_dirs: [fixturesDir]
      },
      context
    )) as any;
    expect(loadResult.shape).toBeTruthy();

    // 2) Get info
    const infoResult = (await toolRegistry.executeTool('get_data_info', { name: 'prices' }, context)) as any;
    expect(infoResult.shape[0]).toBeGreaterThan(0);

    // 3) Compute returns
    const returnsResult = (await toolRegistry.executeTool(
      'compute_returns',
      { name: 'prices', price_column: 'close', return_type: 'simple', result_column: 'close_return' },
      context
    )) as any;
    expect(returnsResult.result_column).toBe('close_return');

    // 4) Stationarity test on returns
    const stationarityResult = (await toolRegistry.executeTool(
      'test_stationarity',
      { name: 'prices', column: 'close_return' },
      context
    )) as any;
    expect(stationarityResult.p_value).toBeDefined();

    // 5) Correlation matrix on numeric columns
    const corrResult = (await toolRegistry.executeTool('compute_correlation_matrix', { name: 'prices' }, context)) as any;
    expect(corrResult.matrix).toBeTruthy();
    }
  );
});

