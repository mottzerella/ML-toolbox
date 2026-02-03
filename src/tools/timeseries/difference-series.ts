import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  order: z.number().int().positive().optional(),
  seasonal: z.number().int().positive().optional(),
  result_column: z.string().optional()
});

const ResultSchema = z.object({
  result_column: z.string(),
  order: z.number(),
  original_length: z.number(),
  result_length: z.number(),
  stationarity_after: z
    .object({
      adf_statistic: z.number(),
      p_value: z.number(),
      is_stationary: z.boolean()
    })
    .nullable(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class DifferenceSeriesTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'difference_series',
    description: 'Apply differencing to achieve stationarity.',
    category: 'timeseries',
    libraryDependencies: ['pandas', 'statsmodels']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'difference_series', params);
  }
}

