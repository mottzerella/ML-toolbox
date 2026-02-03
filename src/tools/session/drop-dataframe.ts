import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string()
});

const ResultSchema = z.object({
  dropped: z.string(),
  memory_freed_mb: z.number()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class DropDataFrameTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'drop_dataframe',
    description: 'Remove a DataFrame from the session to free memory.',
    category: 'session',
    libraryDependencies: ['pandas']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    // Fail-fast if TS metadata doesn't have it.
    context.registry.getDataFrame(params.name);

    const result = await context.executor.execute<Result>('session', 'drop_dataframe', params);
    context.registry.dropDataFrame(params.name);
    return result;
  }
}

