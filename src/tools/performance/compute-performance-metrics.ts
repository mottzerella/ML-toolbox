import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  returns_column: z.string(),
  benchmark_column: z.string().optional(),
  risk_free_rate: z.number().optional(),
  periods_per_year: z.number().int().positive().optional(),
  metrics: z.array(z.string()).optional(),
  var_confidence: z.number().optional()
});

const ResultSchema = z.object({
  metrics: z.record(z.number().nullable()),
  interpretation: z.record(z.string().nullable()),
  warnings: z.array(z.string())
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputePerformanceMetricsTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_performance_metrics',
    description: 'Compute risk-adjusted performance metrics for a returns series.',
    category: 'performance',
    libraryDependencies: ['quantstats']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('performance', 'compute_performance_metrics', params);
  }
}

