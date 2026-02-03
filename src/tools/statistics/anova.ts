import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  value_column: z.string(),
  group_column: z.string(),
  posthoc: z.boolean().optional()
});

const ResultSchema = z.object({
  f_statistic: z.number(),
  p_value: z.number(),
  statistically_significant: z.boolean(),
  group_statistics: z.record(
    z.object({
      mean: z.number(),
      std: z.number(),
      n: z.number()
    })
  ),
  posthoc_results: z.array(
    z.object({
      comparison: z.string(),
      diff: z.number(),
      p_adj: z.number(),
      significant: z.boolean()
    })
  ),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class AnovaTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'anova',
    description: 'Perform one-way ANOVA to compare means across multiple groups.',
    category: 'statistics',
    libraryDependencies: ['scipy', 'statsmodels (posthoc)']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 'anova', params);
  }
}

