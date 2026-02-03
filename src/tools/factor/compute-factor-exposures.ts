import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  returns_column: z.string(),
  factors_dataframe: z.string().optional(),
  factor_columns: z.array(z.string()).optional(),
  model: z.enum(['capm', 'ff3', 'ff5', 'custom']).optional(),
  rolling_window: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  factor_loadings: z.record(z.number()),
  alpha: z.object({
    value: z.number(),
    annualized: z.number(),
    pvalue: z.number(),
    significant: z.boolean()
  }),
  r_squared: z.number(),
  factor_contributions: z.record(z.number()),
  residual_volatility: z.number(),
  rolling_exposures: z.record(z.any()).nullable(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputeFactorExposuresTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_factor_exposures',
    description: 'Compute asset exposures to standard risk factors (Fama-French style).',
    category: 'factor',
    libraryDependencies: ['statsmodels']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('factor', 'compute_factor_exposures', params);
  }
}

