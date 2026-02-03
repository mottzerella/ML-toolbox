import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()),
  n_clusters: z.number().int().positive().optional(),
  max_clusters: z.number().int().positive().optional(),
  standardize: z.boolean().optional(),
  save_labels_as: z.string().optional()
});

const ResultSchema = z.object({
  n_clusters: z.number(),
  selection_method: z.string(),
  cluster_centers: z.array(z.array(z.number())),
  cluster_sizes: z.record(z.number()),
  silhouette_score: z.number(),
  cluster_profiles: z.array(
    z.object({
      cluster: z.number(),
      profile: z.string()
    })
  ),
  labels_saved_as: z.string().nullable()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ClusterAnalysisTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'cluster_analysis',
    description: 'Perform K-Means clustering to identify patterns/segments.',
    category: 'statistics',
    libraryDependencies: ['scikit-learn', 'pandas', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 'cluster_analysis', params);
  }
}

