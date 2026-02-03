import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const PlotDistributionParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  plot_type: z.enum(['histogram', 'kde', 'both']).optional(),
  bins: z.number().int().positive().optional(),
  title: z.string().optional(),
  output_path: z.string().optional()
});

const PlotDistributionResultSchema = z.object({
  plot_path: z.string(),
  plot_base64: z.string(),
  statistics: z.object({
    mean: z.number(),
    median: z.number(),
    mode: z.number(),
    distribution_shape: z.string()
  })
});

type PlotDistributionParams = z.infer<typeof PlotDistributionParamsSchema>;
type PlotDistributionResult = z.infer<typeof PlotDistributionResultSchema>;

export class PlotDistributionTool extends BaseTool<PlotDistributionParams, PlotDistributionResult> {
  metadata: ToolMetadata = {
    name: 'plot_distribution',
    description: 'Generate histogram or KDE plot for a numeric column.',
    category: 'eda',
    libraryDependencies: ['matplotlib', 'seaborn']
  };

  inputSchema = PlotDistributionParamsSchema;
  outputSchema = PlotDistributionResultSchema;

  async execute(params: PlotDistributionParams, context: ToolContext): Promise<PlotDistributionResult> {
    return await context.executor.execute<PlotDistributionResult>('eda', 'plot_distribution', params);
  }
}

