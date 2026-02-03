import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  returns_column: z.string(),
  confidence_levels: z.array(z.number()).optional(),
  garch_model: z.string().optional(),
  horizon: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  var: z.record(z.number()),
  cvar: z.record(z.number()),
  current_volatility: z.number()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class ComputeGarchVarTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'compute_garch_var',
    description: 'Compute Value-at-Risk using GARCH-based volatility forecasts.',
    category: 'volatility',
    libraryDependencies: ['arch', 'scipy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('volatility', 'compute_garch_var', params);
  }
}

