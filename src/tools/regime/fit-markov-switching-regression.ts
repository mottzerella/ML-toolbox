import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  dependent_column: z.string(),
  independent_columns: z.array(z.string()).optional(),
  n_regimes: z.number().int().positive().optional(),
  switching_variance: z.boolean().optional(),
  ar_order: z.number().int().nonnegative().optional()
});

const ResultSchema = z.object({
  regime_parameters: z.array(z.record(z.number())),
  regime_variances: z.array(z.number()),
  transition_matrix: z.array(z.array(z.number())),
  smoothed_probabilities: z.array(z.array(z.number())),
  expected_durations: z.array(z.number()),
  diagnostics: z.object({
    log_likelihood: z.number(),
    aic: z.number(),
    bic: z.number()
  })
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FitMarkovSwitchingRegressionTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'fit_markov_switching_regression',
    description: 'Fit Markov-switching regression with regime-dependent parameters.',
    category: 'regime',
    libraryDependencies: ['statsmodels', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('regime', 'fit_markov_switching_regression', params);
  }
}

