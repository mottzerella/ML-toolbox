import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  date_column: z.string(),
  value_column: z.string(),
  forecast_periods: z.number().int().positive(),
  yearly_seasonality: z.boolean().optional(),
  weekly_seasonality: z.boolean().optional(),
  daily_seasonality: z.boolean().optional(),
  holidays_country: z.string().optional()
});

const ResultSchema = z.record(z.any());

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FitProphetTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'fit_prophet',
    description: 'Fit Prophet model for forecasting with trend and seasonality (optional).',
    category: 'timeseries',
    libraryDependencies: ['prophet (optional)']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'fit_prophet', params);
  }
}

