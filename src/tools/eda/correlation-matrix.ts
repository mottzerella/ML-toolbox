import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const CorrelationMatrixParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()).optional(),
  method: z.enum(['pearson', 'spearman', 'kendall']).optional(),
  min_periods: z.number().int().positive().optional()
});

const CorrelationMatrixResultSchema = z.object({
  method: z.string(),
  matrix: z.record(z.record(z.number())),
  strong_correlations: z.array(
    z.object({
      pair: z.tuple([z.string(), z.string()]),
      correlation: z.number(),
      interpretation: z.string()
    })
  ),
  interpretation: z.string()
});

type CorrelationMatrixParams = z.infer<typeof CorrelationMatrixParamsSchema>;
type CorrelationMatrixResult = z.infer<typeof CorrelationMatrixResultSchema>;

export class ComputeCorrelationMatrixTool extends BaseTool<CorrelationMatrixParams, CorrelationMatrixResult> {
  metadata: ToolMetadata = {
    name: 'compute_correlation_matrix',
    description: 'Calculate pairwise correlation between numeric columns.',
    category: 'eda',
    libraryDependencies: ['pandas', 'numpy']
  };

  inputSchema = CorrelationMatrixParamsSchema;
  outputSchema = CorrelationMatrixResultSchema;

  async execute(params: CorrelationMatrixParams, context: ToolContext): Promise<CorrelationMatrixResult> {
    return await context.executor.execute<CorrelationMatrixResult>('eda', 'compute_correlation_matrix', params);
  }
}

