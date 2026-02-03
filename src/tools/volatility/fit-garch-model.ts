import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  returns_column: z.string(),
  model_type: z.enum(['GARCH', 'EGARCH', 'GJR-GARCH', 'TGARCH']).optional(),
  p: z.number().int().positive().optional(),
  q: z.number().int().positive().optional(),
  mean_model: z.enum(['Zero', 'Constant', 'AR']).optional(),
  distribution: z.enum(['normal', 't', 'skewt', 'ged']).optional(),
  forecast_horizon: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  parameters: z.object({
    omega: z.number().nullable(),
    alpha: z.array(z.number()),
    beta: z.array(z.number()),
    gamma: z.array(z.number()),
    nu: z.number().nullable()
  }),
  diagnostics: z.object({
    aic: z.number(),
    bic: z.number(),
    log_likelihood: z.number(),
    persistence: z.number().nullable(),
    half_life: z.number().nullable()
  }),
  conditional_volatility: z.array(z.number()),
  forecasts: z.object({
    volatility: z.array(z.number()),
    variance: z.array(z.number()),
    confidence_intervals: z.record(z.any())
  }),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FitGarchModelTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'fit_garch_model',
    description: 'Fit GARCH-family models for conditional volatility estimation.',
    category: 'volatility',
    libraryDependencies: ['arch']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('volatility', 'fit_garch_model', params);
  }
}

