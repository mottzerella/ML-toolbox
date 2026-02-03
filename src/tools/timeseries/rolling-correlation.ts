import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column_x: z.string(),
  column_y: z.string(),
  window: z.number().int().positive(),
  min_periods: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  result_column: z.string(),
  current_correlation: z.number(),
  correlation_range: z.object({
    min: z.number(),
    max: z.number(),
    mean: z.number()
  }),
  correlation_stability: z.string(),
  notable_periods: z.array(z.any()),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputeRollingCorrelationTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_rolling_correlation',
    description: 'Calculate rolling correlation between two time series.',
    category: 'timeseries',
    libraryDependencies: ['pandas']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'compute_rolling_correlation', params);
  }
}

