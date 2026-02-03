import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  column: z.string(),
  fit_distributions: z.boolean().optional(),
  tail_percentiles: z.array(z.number()).optional()
});

const ResultSchema = z.object({
  moments: z.object({
    mean: z.number(),
    std: z.number(),
    skewness: z.number(),
    excess_kurtosis: z.number()
  }),
  normality_tests: z.object({
    jarque_bera: z.object({
      statistic: z.number(),
      pvalue: z.number(),
      is_normal: z.boolean()
    }),
    shapiro_wilk: z.object({
      statistic: z.number(),
      pvalue: z.number()
    })
  }),
  tail_analysis: z.object({
    left_tail_ratio: z.number(),
    right_tail_ratio: z.number(),
    percentiles: z.record(z.number())
  }),
  distribution_fits: z.array(
    z.object({
      name: z.string(),
      params: z.record(z.any()),
      aic: z.number(),
      ks_statistic: z.number()
    })
  ),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class AnalyzeDistributionTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'analyze_distribution',
    description: 'Analyze the statistical distribution of a series.',
    category: 'distribution',
    libraryDependencies: ['scipy', 'numpy', 'pandas']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('distribution', 'analyze_distribution', params);
  }
}

