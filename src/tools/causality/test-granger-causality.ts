import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  cause_column: z.string(),
  effect_column: z.string(),
  max_lag: z.number().int().positive().optional(),
  test: z.enum(['ssr_ftest', 'ssr_chi2test', 'lrtest', 'params_ftest']).optional()
});

const ResultSchema = z.object({
  granger_results: z.record(
    z.object({
      statistic: z.number(),
      pvalue: z.number()
    })
  ),
  optimal_lag: z.number().int(),
  is_causal: z.boolean(),
  bidirectional: z.record(z.any()),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class TestGrangerCausalityTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'test_granger_causality',
    description: "Test Granger causality between two time series.",
    category: 'causality',
    libraryDependencies: ['statsmodels']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('causality', 'test_granger_causality', params);
  }
}

