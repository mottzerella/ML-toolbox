import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ComputeReturnsParamsSchema = z.object({
  name: z.string(),
  price_column: z.string(),
  return_type: z.enum(['simple', 'log']).optional(),
  periods: z.number().int().positive().optional(),
  result_column: z.string().optional()
});

const ComputeReturnsResultSchema = z.object({
  result_column: z.string(),
  return_type: z.string(),
  periods: z.number(),
  stats: z.object({
    mean: z.number(),
    std: z.number(),
    min: z.number(),
    max: z.number(),
    skewness: z.number(),
    kurtosis: z.number()
  })
});

type ComputeReturnsParams = z.infer<typeof ComputeReturnsParamsSchema>;
type ComputeReturnsResult = z.infer<typeof ComputeReturnsResultSchema>;

export class ComputeReturnsTool extends BaseTool<ComputeReturnsParams, ComputeReturnsResult> {
  metadata: ToolMetadata = {
    name: 'compute_returns',
    description: 'Calculate financial returns (simple or log) from a price series.',
    category: 'data_preparation',
    libraryDependencies: ['pandas', 'numpy', 'scipy'],
    relatedTools: ['compute_volatility', 'test_stationarity']
  };

  inputSchema = ComputeReturnsParamsSchema;
  outputSchema = ComputeReturnsResultSchema;

  async execute(params: ComputeReturnsParams, context: ToolContext): Promise<ComputeReturnsResult> {
    const result = await context.executor.execute<ComputeReturnsResult>('data_prep', 'compute_returns', params);

    const info = await context.executor.execute<{
      shape: [number, number];
      columns: { name: string; dtype: string }[];
      memory_usage_mb: number;
    }>('data_prep', 'get_data_info', { name: params.name });

    context.registry.registerDataFrame({
      name: params.name,
      shape: info.shape,
      columns: info.columns.map((c) => c.name),
      dtypes: Object.fromEntries(info.columns.map((c) => [c.name, c.dtype])),
      memoryBytes: Math.round(info.memory_usage_mb * 1024 * 1024),
      createdAt: new Date(),
      lastAccessedAt: new Date()
    });

    return result;
  }
}

