import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  rows: z.number().int().positive().optional(),
  position: z.enum(['head', 'tail', 'sample']).optional(),
  columns: z.array(z.string()).optional()
});

const ResultSchema = z.object({
  name: z.string(),
  position: z.string(),
  rows_returned: z.number(),
  total_rows: z.number(),
  data: z.array(z.record(z.any()))
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class PreviewDataTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'preview_data',
    description: 'Preview rows from a DataFrame with pagination support.',
    category: 'session',
    libraryDependencies: ['pandas']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    // Ensure df exists in TS registry (fail-fast) before asking Python.
    context.registry.getDataFrame(params.name);
    return await context.executor.execute<Result>('session', 'preview_data', params);
  }
}

