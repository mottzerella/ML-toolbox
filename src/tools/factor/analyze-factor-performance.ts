import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  factor_dataframe: z.string(),
  prices_dataframe: z.string(),
  factor_column: z.string(),
  quantiles: z.number().int().positive().optional(),
  periods: z.array(z.number().int().positive()).optional(),
  groupby_column: z.string().optional()
});

const ResultSchema = z.object({
  information_coefficient: z.object({
    mean_ic: z.number(),
    ic_std: z.number(),
    ic_t_stat: z.number(),
    ic_pvalue: z.number(),
    ic_time_series: z.array(z.record(z.any()))
  }),
  quantile_returns: z.record(z.any()),
  factor_weighted_returns: z.record(z.any()),
  turnover: z.object({
    mean_turnover: z.number(),
    turnover_by_quantile: z.record(z.any())
  }),
  autocorrelation: z.number(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class AnalyzeFactorPerformanceTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'analyze_factor_performance',
    description: 'Analyze predictive power of a cross-sectional factor.',
    category: 'factor',
    libraryDependencies: ['alphalens-reloaded']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('factor', 'analyze_factor_performance', params);
  }
}

