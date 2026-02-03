import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({});

const ResultSchema = z.object({
  dataframes: z.array(
    z.object({
      name: z.string(),
      shape: z.tuple([z.number(), z.number()]),
      memory_mb: z.number()
    })
  ),
  total_memory_mb: z.number()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ListDataFramesTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'list_dataframes',
    description: 'List all DataFrames currently loaded in the session.',
    category: 'session',
    libraryDependencies: ['pandas']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(_params: Params, context: ToolContext): Promise<Result> {
    // Use TS metadata registry as canonical for tool listing.
    const frames = context.registry.listDataFrames().map((m) => ({
      name: m.name,
      shape: m.shape,
      memory_mb: m.memoryBytes / (1024 * 1024)
    }));
    const total = frames.reduce((acc, f) => acc + f.memory_mb, 0);

    return { dataframes: frames, total_memory_mb: total };
  }
}

