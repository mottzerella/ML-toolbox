import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  columns: z.array(z.string()).optional(),
  measures: z.array(z.string()).optional(),
  test_independence: z.boolean().optional(),
  n_permutations: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  distance_correlation_matrix: z.array(z.any()).nullable(),
  mutual_information_matrix: z.array(z.any()).nullable(),
  mic_matrix: z.array(z.any()).optional(),
  independence_tests: z.record(z.any()).nullable(),
  pearson_comparison: z.record(z.any()),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputeNonlinearDependenciesTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_nonlinear_dependencies',
    description: 'Compute non-linear dependency measures between variables.',
    category: 'nonlinear',
    libraryDependencies: ['dcor', 'scikit-learn']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('nonlinear', 'compute_nonlinear_dependencies', params);
  }
}

