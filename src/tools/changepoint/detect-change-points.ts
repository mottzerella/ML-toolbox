import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  column: z.string(),
  method: z.enum(['pelt', 'binseg', 'bottomup', 'window']).optional(),
  cost_function: z.enum(['l1', 'l2', 'rbf', 'normal', 'ar']).optional(),
  penalty: z.enum(['bic', 'aic', 'manual']).optional(),
  manual_penalty: z.number().optional(),
  min_segment_length: z.number().int().positive().optional(),
  n_change_points: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  change_points: z.array(z.number().int()),
  change_point_dates: z.array(z.string()),
  n_segments: z.number().int(),
  segment_statistics: z.array(z.record(z.any())),
  confidence: z.array(z.any())
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class DetectChangePointsTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'detect_change_points',
    description: 'Detect structural breaks in time series using change-point algorithms.',
    category: 'changepoint',
    libraryDependencies: ['ruptures', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('changepoint', 'detect_change_points', params);
  }
}

