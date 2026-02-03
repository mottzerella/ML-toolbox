import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ValueCountsParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  normalize: z.boolean().optional(),
  top_n: z.number().int().positive().optional(),
  include_cumulative: z.boolean().optional()
});

const ValueCountsResultSchema = z.object({
  column: z.string(),
  unique_count: z.number(),
  distribution: z.array(
    z.object({
      value: z.string().nullable(),
      count: z.number(),
      percentage: z.number(),
      cumulative: z.number().optional()
    })
  )
});

type ValueCountsParams = z.infer<typeof ValueCountsParamsSchema>;
type ValueCountsResult = z.infer<typeof ValueCountsResultSchema>;

export class ValueCountsTool extends BaseTool<ValueCountsParams, ValueCountsResult> {
  metadata: ToolMetadata = {
    name: 'value_counts',
    description: 'Get frequency distribution for a categorical column.',
    category: 'eda',
    libraryDependencies: ['pandas']
  };

  inputSchema = ValueCountsParamsSchema;
  outputSchema = ValueCountsResultSchema;

  async execute(params: ValueCountsParams, context: ToolContext): Promise<ValueCountsResult> {
    return await context.executor.execute<ValueCountsResult>('eda', 'value_counts', params);
  }
}

