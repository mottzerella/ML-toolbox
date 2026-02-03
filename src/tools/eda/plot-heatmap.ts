import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const PlotHeatmapParamsSchema = z.object({
  name: z.string(),
  columns: z.array(z.string()).optional(),
  method: z.enum(['pearson', 'spearman', 'kendall']).optional(),
  annotate: z.boolean().optional(),
  cmap: z.string().optional(),
  output_path: z.string().optional()
});

const PlotHeatmapResultSchema = z.object({
  plot_path: z.string(),
  plot_base64: z.string(),
  interpretation: z.string()
});

type PlotHeatmapParams = z.infer<typeof PlotHeatmapParamsSchema>;
type PlotHeatmapResult = z.infer<typeof PlotHeatmapResultSchema>;

export class PlotCorrelationHeatmapTool extends BaseTool<PlotHeatmapParams, PlotHeatmapResult> {
  metadata: ToolMetadata = {
    name: 'plot_correlation_heatmap',
    description: 'Generate correlation matrix heatmap visualization.',
    category: 'eda',
    libraryDependencies: ['matplotlib', 'seaborn']
  };

  inputSchema = PlotHeatmapParamsSchema;
  outputSchema = PlotHeatmapResultSchema;

  async execute(params: PlotHeatmapParams, context: ToolContext): Promise<PlotHeatmapResult> {
    return await context.executor.execute<PlotHeatmapResult>('eda', 'plot_correlation_heatmap', params);
  }
}

