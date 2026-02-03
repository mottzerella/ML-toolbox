import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  n_splits: z.number().int().positive().optional(),
  method: z.enum(['purged_kfold', 'combinatorial_purged', 'walk_forward']).optional(),
  purge_window: z.number().int().nonnegative().optional(),
  embargo_pct: z.number().optional(),
  test_size: z.number().optional()
});

const ResultSchema = z.object({
  splits: z.array(z.record(z.any())),
  n_paths: z.number().int().nullable(),
  effective_train_size: z.array(z.number().int()),
  visualization_data: z.record(z.any())
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class CreatePurgedCvSplitsTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'create_purged_cv_splits',
    description: 'Generate train/test splits for time series that prevent data leakage.',
    category: 'cv',
    libraryDependencies: ['skfolio']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('cv', 'create_purged_cv_splits', params);
  }
}

