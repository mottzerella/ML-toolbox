import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const PlotScatterParamsSchema = z.object({
  name: z.string(),
  x_column: z.string(),
  y_column: z.string(),
  color_by: z.string().optional(),
  size_by: z.string().optional(),
  add_regression: z.boolean().optional(),
  output_path: z.string().optional()
});

const PlotScatterResultSchema = z.object({
  plot_path: z.string(),
  plot_base64: z.string(),
  correlation: z.number(),
  regression: z.object({
    slope: z.number(),
    intercept: z.number(),
    r_squared: z.number()
  })
});

type PlotScatterParams = z.infer<typeof PlotScatterParamsSchema>;
type PlotScatterResult = z.infer<typeof PlotScatterResultSchema>;

export class PlotScatterTool extends BaseTool<PlotScatterParams, PlotScatterResult> {
  metadata: ToolMetadata = {
    name: 'plot_scatter',
    description: 'Generate scatter plot to visualize relationship between two variables.',
    category: 'eda',
    libraryDependencies: ['matplotlib', 'seaborn', 'scipy']
  };

  inputSchema = PlotScatterParamsSchema;
  outputSchema = PlotScatterResultSchema;

  async execute(params: PlotScatterParams, context: ToolContext): Promise<PlotScatterResult> {
    return await context.executor.execute<PlotScatterResult>('eda', 'plot_scatter', params);
  }
}

