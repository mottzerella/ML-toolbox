import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const HandleOutliersParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()).optional(),
  method: z.enum(['zscore', 'iqr', 'mad']),
  threshold: z.number().optional(),
  action: z.enum(['detect_only', 'clip', 'remove', 'replace_median']).optional()
});

const HandleOutliersResultSchema = z.object({
  outliers_detected: z.record(
    z.object({
      count: z.number(),
      indices: z.array(z.any()),
      values: z.array(z.any()),
      truncated: z.boolean()
    })
  ),
  action_taken: z.string(),
  rows_affected: z.number()
});

type HandleOutliersParams = z.infer<typeof HandleOutliersParamsSchema>;
type HandleOutliersResult = z.infer<typeof HandleOutliersResultSchema>;

export class HandleOutliersTool extends BaseTool<HandleOutliersParams, HandleOutliersResult> {
  metadata: ToolMetadata = {
    name: 'handle_outliers',
    description: 'Detect and optionally handle outliers using statistical methods.',
    category: 'data_preparation',
    libraryDependencies: ['pandas', 'numpy', 'scipy (optional)'],
    relatedTools: ['summarize_statistics', 'plot_boxplot']
  };

  inputSchema = HandleOutliersParamsSchema;
  outputSchema = HandleOutliersResultSchema;

  async execute(params: HandleOutliersParams, context: ToolContext): Promise<HandleOutliersResult> {
    const result = await context.executor.execute<HandleOutliersResult>('data_prep', 'handle_outliers', params);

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

