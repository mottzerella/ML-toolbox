import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  feature_columns: z.array(z.string()),
  target_column: z.string(),
  model_type: z.enum(['random_forest', 'xgboost', 'lightgbm', 'ridge', 'lasso']),
  model_params: z.record(z.any()).optional(),
  cv_method: z.enum(['purged_kfold', 'combinatorial_purged', 'walk_forward']).optional(),
  n_splits: z.number().int().positive().optional(),
  scoring: z.array(z.string()).optional()
});

const ResultSchema = z.object({
  scores: z.record(z.any()),
  score_distributions: z.record(z.any()),
  feature_importances: z.object({
    mean: z.record(z.any()),
    std: z.record(z.any())
  }),
  overfitting_metrics: z.object({
    train_test_gap: z.number(),
    probability_of_overfit: z.number()
  }),
  per_split_results: z.array(z.record(z.any()))
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class EvaluateModelWithPurgedCvTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'evaluate_model_with_purged_cv',
    description: 'Evaluate ML model using purged cross-validation.',
    category: 'cv',
    libraryDependencies: ['sklearn', 'skfolio']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('cv', 'evaluate_model_with_purged_cv', params);
  }
}

