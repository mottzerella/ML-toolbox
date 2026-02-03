import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  lags: z.number().int().positive().optional(),
  alpha: z.number().optional(),
  output_path: z.string().optional()
});

const ResultSchema = z.object({
  plot_path: z.string(),
  plot_base64: z.string(),
  significant_acf_lags: z.array(z.number()),
  significant_pacf_lags: z.array(z.number()),
  suggested_arima_order: z.any().nullable(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class PlotACFPACFTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'plot_acf_pacf',
    description: 'Generate ACF and PACF plots for autocorrelation analysis.',
    category: 'timeseries',
    libraryDependencies: ['statsmodels', 'matplotlib']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'plot_acf_pacf', params);
  }
}

