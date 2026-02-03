import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const LoadDataParamsSchema = z.object({
  source: z.string().describe('Absolute file path to data source'),
  format: z.enum(['csv', 'excel', 'parquet', 'json']).optional().describe('File format (auto-detected if omitted)'),
  name: z.string().describe('Identifier for this DataFrame in the session'),
  parse_dates: z.array(z.string()).optional().describe('Column names to parse as datetime'),
  index_col: z.string().optional().describe('Column to use as index'),
  nrows: z.number().positive().optional().describe('Limit rows loaded (for sampling large files)'),
  allowed_dirs: z.array(z.string()).optional().describe('Absolute directory allowlist for file IO')
});

const LoadDataResultSchema = z.object({
  shape: z.tuple([z.number(), z.number()]),
  columns: z.array(z.string()),
  dtypes: z.record(z.string()),
  memory_bytes: z.number()
});

type LoadDataParams = z.infer<typeof LoadDataParamsSchema>;
type LoadDataResult = z.infer<typeof LoadDataResultSchema>;

export class LoadDataTool extends BaseTool<LoadDataParams, LoadDataResult> {
  metadata: ToolMetadata = {
    name: 'load_data',
    description:
      'Load data from CSV, Excel, Parquet, or JSON into a named DataFrame. ' +
      'The DataFrame will be stored in the session and can be referenced by name in subsequent operations.',
    category: 'data_preparation',
    libraryDependencies: ['pandas'],
    relatedTools: ['get_data_info', 'preview_data', 'filter_data']
  };

  inputSchema = LoadDataParamsSchema;
  outputSchema = LoadDataResultSchema;

  async execute(params: LoadDataParams, context: ToolContext): Promise<LoadDataResult> {
    const result = await context.executor.execute<LoadDataResult>('data_prep', 'load_data', params);

    context.registry.registerDataFrame({
      name: params.name,
      shape: result.shape,
      columns: result.columns,
      dtypes: result.dtypes,
      memoryBytes: result.memory_bytes,
      createdAt: new Date(),
      lastAccessedAt: new Date()
    });

    return result;
  }
}

