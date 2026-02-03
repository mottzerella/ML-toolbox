import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  order: z.array(z.number().int().nonnegative()).optional(),
  seasonal_order: z.array(z.number().int().nonnegative()).optional(),
  forecast_periods: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  model: z.string(),
  order_selection: z.string(),
  aic: z.number(),
  bic: z.number(),
  coefficients: z.record(z.record(z.any())),
  residual_diagnostics: z.record(z.any()),
  forecast: z.array(
    z.object({
      period: z.number(),
      value: z.number(),
      lower_95: z.number(),
      upper_95: z.number()
    })
  ),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FitArimaTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'fit_arima',
    description: 'Fit ARIMA model for time series forecasting.',
    category: 'timeseries',
    libraryDependencies: ['statsmodels', 'pmdarima (auto)']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'fit_arima', params);
  }
}

