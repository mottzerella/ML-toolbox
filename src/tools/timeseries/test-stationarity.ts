import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  max_lags: z.number().int().positive().optional(),
  regression: z.enum(['c', 'ct', 'n']).optional()
});

const ResultSchema = z.object({
  adf_statistic: z.number(),
  p_value: z.number(),
  critical_values: z.record(z.number()),
  is_stationary: z.boolean(),
  interpretation: z.string(),
  recommendation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class TestStationarityTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'test_stationarity',
    description: 'Test if a time series is stationary using Augmented Dickey-Fuller test.',
    category: 'timeseries',
    libraryDependencies: ['statsmodels']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'test_stationarity', params);
  }
}

