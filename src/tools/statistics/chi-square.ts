import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column_x: z.string(),
  column_y: z.string()
});

const ResultSchema = z.object({
  chi2_statistic: z.number(),
  p_value: z.number(),
  degrees_of_freedom: z.number(),
  expected_frequencies: z.array(z.array(z.number())),
  cramers_v: z.number(),
  statistically_significant: z.boolean(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ChiSquareTestTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'chi_square_test',
    description: 'Test independence between categorical variables.',
    category: 'statistics',
    libraryDependencies: ['scipy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 'chi_square_test', params);
  }
}

