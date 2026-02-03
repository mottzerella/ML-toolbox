import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const CleanMissingParamsSchema = z.object({
  name: z.string(),
  strategy: z.enum([
    'drop_rows',
    'drop_cols',
    'fill_mean',
    'fill_median',
    'fill_mode',
    'fill_value',
    'fill_forward',
    'fill_backward',
    'interpolate'
  ]),
  columns: z.array(z.string()).optional(),
  fill_value: z.any().optional(),
  threshold: z.number().optional()
});

const CleanMissingResultSchema = z.object({
  rows_before: z.number(),
  rows_after: z.number(),
  rows_affected: z.number(),
  columns_affected: z.array(z.string()),
  strategy_applied: z.string()
});

type CleanMissingParams = z.infer<typeof CleanMissingParamsSchema>;
type CleanMissingResult = z.infer<typeof CleanMissingResultSchema>;

export class CleanMissingValuesTool extends BaseTool<CleanMissingParams, CleanMissingResult> {
  metadata: ToolMetadata = {
    name: 'clean_missing_values',
    description: 'Handle missing values through configurable strategies (drop, fill, interpolate).',
    category: 'data_preparation',
    libraryDependencies: ['pandas', 'numpy'],
    relatedTools: ['get_data_info', 'handle_outliers']
  };

  inputSchema = CleanMissingParamsSchema;
  outputSchema = CleanMissingResultSchema;

  async execute(params: CleanMissingParams, context: ToolContext): Promise<CleanMissingResult> {
    const result = await context.executor.execute<CleanMissingResult>('data_prep', 'clean_missing_values', params);
    // Refresh TS metadata registry via get_data_info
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

