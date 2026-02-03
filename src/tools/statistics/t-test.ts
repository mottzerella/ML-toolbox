import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  test_type: z.enum(['one_sample', 'two_sample_independent', 'two_sample_paired']),
  column: z.string(),
  group_column: z.string().optional(),
  population_mean: z.number().optional(),
  alternative: z.enum(['two-sided', 'less', 'greater']).optional()
});

const ResultSchema = z.object({
  test_type: z.string(),
  t_statistic: z.number(),
  p_value: z.number(),
  degrees_of_freedom: z.number(),
  group_means: z.record(z.number()).nullable(),
  effect_size_cohens_d: z.number().nullable(),
  statistically_significant: z.boolean(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class TTestTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 't_test',
    description: 'Perform t-test to compare means between groups or against a value.',
    category: 'statistics',
    libraryDependencies: ['scipy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 't_test', params);
  }
}

