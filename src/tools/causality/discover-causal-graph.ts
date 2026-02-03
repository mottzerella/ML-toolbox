import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  columns: z.array(z.string()),
  max_lag: z.number().int().positive().optional(),
  algorithm: z.enum(['pcmci', 'pcmci_plus', 'lpcmci']).optional(),
  independence_test: z.enum(['parcorr', 'gpdc', 'cmiknn']).optional(),
  significance_level: z.number().optional(),
  fdr_correction: z.boolean().optional()
});

const ResultSchema = z.object({
  causal_graph: z.record(z.array(z.record(z.any()))),
  adjacency_matrix: z.array(z.any()),
  significant_links: z.array(z.record(z.any())),
  autocorrelations: z.record(z.array(z.record(z.any()))),
  graph_summary: z.string(),
  visualization_data: z.record(z.any())
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class DiscoverCausalGraphTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'discover_causal_graph',
    description: 'Discover causal relationships between time series using PCMCI-family algorithms.',
    category: 'causality',
    libraryDependencies: ['tigramite', 'statsmodels']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('causality', 'discover_causal_graph', params);
  }
}

