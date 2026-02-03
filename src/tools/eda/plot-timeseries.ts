import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const HighlightPeriodSchema = z.object({
  start: z.string(),
  end: z.string(),
  label: z.string().optional(),
  color: z.string().optional()
});

const PlotTimeSeriesParamsSchema = z.object({
  name: z.string(),
  date_column: z.string().optional(),
  value_columns: z.array(z.string()),
  secondary_y: z.array(z.string()).optional(),
  highlight_periods: z.array(HighlightPeriodSchema).optional(),
  add_trend: z.boolean().optional(),
  output_path: z.string().optional()
});

const PlotTimeSeriesResultSchema = z.object({
  plot_path: z.string(),
  plot_base64: z.string(),
  observations: z.array(z.string())
});

type PlotTimeSeriesParams = z.infer<typeof PlotTimeSeriesParamsSchema>;
type PlotTimeSeriesResult = z.infer<typeof PlotTimeSeriesResultSchema>;

export class PlotTimeSeriesTool extends BaseTool<PlotTimeSeriesParams, PlotTimeSeriesResult> {
  metadata: ToolMetadata = {
    name: 'plot_time_series',
    description: 'Generate time series line plot with optional overlays.',
    category: 'eda',
    libraryDependencies: ['matplotlib', 'pandas']
  };

  inputSchema = PlotTimeSeriesParamsSchema;
  outputSchema = PlotTimeSeriesResultSchema;

  async execute(params: PlotTimeSeriesParams, context: ToolContext): Promise<PlotTimeSeriesResult> {
    return await context.executor.execute<PlotTimeSeriesResult>('eda', 'plot_time_series', params);
  }
}

