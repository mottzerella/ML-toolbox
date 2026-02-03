import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const PlotBoxplotParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()),
  group_by: z.string().optional(),
  show_outliers: z.boolean().optional(),
  output_path: z.string().optional()
});

const PlotBoxplotResultSchema = z.object({
  plot_path: z.string(),
  plot_base64: z.string(),
  outlier_summary: z.record(
    z.object({
      outlier_count: z.number(),
      iqr: z.number(),
      lower_fence: z.number(),
      upper_fence: z.number()
    })
  )
});

type PlotBoxplotParams = z.infer<typeof PlotBoxplotParamsSchema>;
type PlotBoxplotResult = z.infer<typeof PlotBoxplotResultSchema>;

export class PlotBoxplotTool extends BaseTool<PlotBoxplotParams, PlotBoxplotResult> {
  metadata: ToolMetadata = {
    name: 'plot_boxplot',
    description: 'Generate box plots for outlier visualization and distribution comparison.',
    category: 'eda',
    libraryDependencies: ['matplotlib', 'seaborn']
  };

  inputSchema = PlotBoxplotParamsSchema;
  outputSchema = PlotBoxplotResultSchema;

  async execute(params: PlotBoxplotParams, context: ToolContext): Promise<PlotBoxplotResult> {
    return await context.executor.execute<PlotBoxplotResult>('eda', 'plot_boxplot', params);
  }
}

