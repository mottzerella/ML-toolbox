import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const TransformationSpecSchema = z.object({
  column: z.string(),
  operation: z.enum(['standardize', 'normalize', 'log', 'log1p', 'to_datetime', 'to_category', 'one_hot']),
  new_column: z.string().optional(),
  params: z.record(z.any()).optional()
});

const TransformColumnsParamsSchema = z.object({
  name: z.string(),
  transformations: z.array(TransformationSpecSchema)
});

const TransformColumnsResultSchema = z.object({
  transformations_applied: z.number(),
  new_columns: z.array(z.string()),
  columns_modified: z.array(z.string())
});

type TransformColumnsParams = z.infer<typeof TransformColumnsParamsSchema>;
type TransformColumnsResult = z.infer<typeof TransformColumnsResultSchema>;

export class TransformColumnsTool extends BaseTool<TransformColumnsParams, TransformColumnsResult> {
  metadata: ToolMetadata = {
    name: 'transform_columns',
    description: 'Apply transformations to columns (scaling, encoding, type conversion).',
    category: 'data_preparation',
    libraryDependencies: ['pandas', 'numpy', 'scikit-learn (optional)'],
    relatedTools: ['get_data_info']
  };

  inputSchema = TransformColumnsParamsSchema;
  outputSchema = TransformColumnsResultSchema;

  async execute(params: TransformColumnsParams, context: ToolContext): Promise<TransformColumnsResult> {
    const result = await context.executor.execute<TransformColumnsResult>('data_prep', 'transform_columns', params);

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

