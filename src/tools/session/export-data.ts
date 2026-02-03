import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  path: z.string(),
  format: z.enum(['csv', 'excel', 'parquet', 'json']).optional(),
  columns: z.array(z.string()).optional(),
  allowed_dirs: z.array(z.string()).optional()
});

const ResultSchema = z.object({
  exported_to: z.string(),
  format: z.string(),
  rows: z.number(),
  columns: z.number(),
  file_size_mb: z.number()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ExportDataTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'export_data',
    description: 'Export a DataFrame to a file.',
    category: 'session',
    libraryDependencies: ['pandas', 'pyarrow (parquet)']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    // Fail-fast if TS metadata doesn't have it.
    context.registry.getDataFrame(params.name);
    return await context.executor.execute<Result>('session', 'export_data', params);
  }
}

