import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  windows: z.array(z.number().int().positive()).optional(),
  annualize: z.boolean().optional(),
  compute_var: z.boolean().optional(),
  var_confidence: z.number().optional()
});

const ResultSchema = z.object({
  volatility_columns_created: z.array(z.string()),
  current_volatility: z.record(z.any()),
  volatility_regime: z.string(),
  var_95: z.number().nullable(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputeVolatilityTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_volatility',
    description: 'Calculate rolling volatility and related risk metrics.',
    category: 'timeseries',
    libraryDependencies: ['pandas', 'numpy', 'scipy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'compute_volatility', params);
  }
}

