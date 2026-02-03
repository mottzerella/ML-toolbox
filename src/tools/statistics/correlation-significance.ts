import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column_x: z.string(),
  column_y: z.string(),
  method: z.enum(['pearson', 'spearman']).optional(),
  alpha: z.number().optional()
});

const ResultSchema = z.object({
  correlation: z.number(),
  p_value: z.number(),
  statistically_significant: z.boolean(),
  confidence_interval: z.tuple([z.number(), z.number()]),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class CorrelationSignificanceTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'correlation_significance',
    description: 'Test statistical significance of correlation between two variables.',
    category: 'statistics',
    libraryDependencies: ['scipy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 'correlation_significance', params);
  }
}

