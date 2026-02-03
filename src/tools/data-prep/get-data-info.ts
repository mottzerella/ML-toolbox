import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const GetDataInfoParamsSchema = z.object({
  name: z.string().describe('DataFrame identifier')
});

const GetDataInfoResultSchema = z.object({
  name: z.string(),
  shape: z.tuple([z.number(), z.number()]),
  columns: z.array(
    z.object({
      name: z.string(),
      dtype: z.string(),
      missing: z.number(),
      missing_pct: z.number()
    })
  ),
  memory_usage_mb: z.number(),
  index_type: z.string(),
  is_time_series: z.boolean(),
  date_range: z
    .object({
      start: z.string(),
      end: z.string()
    })
    .nullable()
});

type GetDataInfoParams = z.infer<typeof GetDataInfoParamsSchema>;
type GetDataInfoResult = z.infer<typeof GetDataInfoResultSchema>;

export class GetDataInfoTool extends BaseTool<GetDataInfoParams, GetDataInfoResult> {
  metadata: ToolMetadata = {
    name: 'get_data_info',
    description:
      'Retrieve comprehensive metadata about a loaded DataFrame including shape, types, missing values, and memory usage.',
    category: 'data_preparation',
    libraryDependencies: ['pandas'],
    relatedTools: ['preview_data', 'summarize_statistics']
  };

  inputSchema = GetDataInfoParamsSchema;
  outputSchema = GetDataInfoResultSchema;

  async execute(params: GetDataInfoParams, context: ToolContext): Promise<GetDataInfoResult> {
    const result = await context.executor.execute<GetDataInfoResult>('data_prep', 'get_data_info', params);

    // Refresh TS metadata registry (best-effort; uses memory_usage_mb converted back to bytes)
    context.registry.registerDataFrame({
      name: params.name,
      shape: result.shape,
      columns: result.columns.map((c) => c.name),
      dtypes: Object.fromEntries(result.columns.map((c) => [c.name, c.dtype])),
      memoryBytes: Math.round(result.memory_usage_mb * 1024 * 1024),
      createdAt: new Date(),
      lastAccessedAt: new Date()
    });

    return result;
  }
}

