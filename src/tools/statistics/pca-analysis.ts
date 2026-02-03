import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()),
  n_components: z.number().int().positive().optional(),
  variance_threshold: z.number().optional(),
  standardize: z.boolean().optional()
});

const ResultSchema = z.object({
  n_components: z.number(),
  explained_variance_ratio: z.array(z.number()),
  cumulative_variance: z.array(z.number()),
  loadings: z.record(z.record(z.number())),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class PCAAnalysisTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'pca_analysis',
    description: 'Perform Principal Component Analysis for dimensionality reduction and pattern discovery.',
    category: 'statistics',
    libraryDependencies: ['scikit-learn', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 'pca_analysis', params);
  }
}

