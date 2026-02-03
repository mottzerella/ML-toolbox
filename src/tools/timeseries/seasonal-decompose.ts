import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  model: z.enum(['additive', 'multiplicative']).optional(),
  period: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  model: z.string(),
  period_detected: z.number(),
  components_saved: z.object({
    trend: z.string(),
    seasonal: z.string(),
    residual: z.string()
  }),
  seasonal_strength: z.number(),
  trend_strength: z.number(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class SeasonalDecomposeTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'seasonal_decompose',
    description: 'Decompose time series into trend, seasonal, and residual components.',
    category: 'timeseries',
    libraryDependencies: ['statsmodels', 'pandas', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'seasonal_decompose', params);
  }
}

