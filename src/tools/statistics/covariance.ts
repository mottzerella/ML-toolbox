import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()).optional(),
  annualize: z.boolean().optional(),
  periods_per_year: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  covariance_matrix: z.record(z.record(z.number())),
  annualized: z.boolean(),
  portfolio_application: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputeCovarianceTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_covariance',
    description: 'Calculate covariance matrix for portfolio risk analysis.',
    category: 'statistics',
    libraryDependencies: ['pandas', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 'compute_covariance', params);
  }
}

