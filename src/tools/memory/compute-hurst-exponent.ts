import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  column: z.string(),
  method: z.enum(['rs', 'dma', 'dsod']).optional(),
  min_window: z.number().int().positive().optional(),
  max_window: z.number().int().positive().nullable().optional()
});

const ResultSchema = z.object({
  hurst_exponent: z.number(),
  confidence_interval: z.array(z.number()),
  regime: z.enum(['mean_reverting', 'random_walk', 'trending']),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputeHurstExponentTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_hurst_exponent',
    description: 'Compute Hurst exponent to characterize time series memory.',
    category: 'memory',
    libraryDependencies: ['hurst', 'numpy', 'pandas']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('memory', 'compute_hurst_exponent', params);
  }
}

