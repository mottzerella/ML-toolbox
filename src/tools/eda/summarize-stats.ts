import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const SummarizeStatsParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()).optional(),
  percentiles: z.array(z.number()).optional(),
  include_distribution: z.boolean().optional()
});

const SummarizeStatsResultSchema = z.object({
  statistics: z.record(z.record(z.any()))
});

type SummarizeStatsParams = z.infer<typeof SummarizeStatsParamsSchema>;
type SummarizeStatsResult = z.infer<typeof SummarizeStatsResultSchema>;

export class SummarizeStatisticsTool extends BaseTool<SummarizeStatsParams, SummarizeStatsResult> {
  metadata: ToolMetadata = {
    name: 'summarize_statistics',
    description: 'Generate summary statistics for numeric columns.',
    category: 'eda',
    libraryDependencies: ['pandas', 'scipy']
  };

  inputSchema = SummarizeStatsParamsSchema;
  outputSchema = SummarizeStatsResultSchema;

  async execute(params: SummarizeStatsParams, context: ToolContext): Promise<SummarizeStatsResult> {
    return await context.executor.execute<SummarizeStatsResult>('eda', 'summarize_statistics', params);
  }
}

