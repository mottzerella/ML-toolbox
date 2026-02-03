import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column_x: z.string(),
  column_y: z.string(),
  method: z.enum(['engle_granger', 'johansen']).optional()
});

const ResultSchema = z.object({
  method: z.string(),
  test_statistic: z.number(),
  p_value: z.number(),
  critical_values: z.record(z.number()),
  is_cointegrated: z.boolean(),
  hedge_ratio: z.number(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class TestCointegrationTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'test_cointegration',
    description: 'Test for cointegration between two non-stationary series.',
    category: 'timeseries',
    libraryDependencies: ['statsmodels']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'test_cointegration', params);
  }
}

