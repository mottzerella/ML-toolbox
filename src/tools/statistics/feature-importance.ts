import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  target_column: z.string(),
  feature_columns: z.array(z.string()).optional(),
  model_type: z.enum(['random_forest', 'decision_tree', 'gradient_boosting']).optional(),
  task_type: z.enum(['classification', 'regression']).optional(),
  n_estimators: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  model_type: z.string(),
  task_type: z.string(),
  feature_importances: z.array(
    z.object({
      feature: z.string(),
      importance: z.number(),
      rank: z.number()
    })
  ),
  model_performance: z.record(z.any()),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FeatureImportanceTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'feature_importance',
    description: 'Determine feature importance using a simple tree-based model.',
    category: 'statistics',
    libraryDependencies: ['scikit-learn', 'pandas', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('statistics', 'feature_importance', params);
  }
}

