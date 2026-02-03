import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ComputeRollingParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  window: z.number().int().positive(),
  statistics: z.array(z.enum(['mean', 'std', 'min', 'max', 'sum', 'var', 'skew', 'kurt'])),
  min_periods: z.number().int().positive().optional()
});

const ComputeRollingResultSchema = z.object({
  columns_created: z.array(z.string()),
  window: z.number(),
  null_rows_created: z.number()
});

type ComputeRollingParams = z.infer<typeof ComputeRollingParamsSchema>;
type ComputeRollingResult = z.infer<typeof ComputeRollingResultSchema>;

export class ComputeRollingStatsTool extends BaseTool<ComputeRollingParams, ComputeRollingResult> {
  metadata: ToolMetadata = {
    name: 'compute_rolling_stats',
    description: 'Calculate rolling window statistics (mean, std, min, max, etc.).',
    category: 'data_preparation',
    libraryDependencies: ['pandas', 'numpy'],
    relatedTools: ['plot_time_series', 'detect_anomalies']
  };

  inputSchema = ComputeRollingParamsSchema;
  outputSchema = ComputeRollingResultSchema;

  async execute(params: ComputeRollingParams, context: ToolContext): Promise<ComputeRollingResult> {
    const result = await context.executor.execute<ComputeRollingResult>('data_prep', 'compute_rolling_stats', params);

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

