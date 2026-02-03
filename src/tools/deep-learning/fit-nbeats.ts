import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';
import { MCPToolError, ErrorCode } from '../../utils/errors.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  target_column: z.string(),
  context_length: z.number().int().positive().optional(),
  prediction_length: z.number().int().positive().optional(),
  stack_types: z.array(z.string()).optional(),
  num_blocks: z.number().int().positive().optional(),
  num_layers: z.number().int().positive().optional(),
  layer_size: z.number().int().positive().optional(),
  max_epochs: z.number().int().positive().optional()
});

const ResultSchema = z.object({
  predictions: z.object({
    point_forecast: z.array(z.number()),
    confidence_intervals: z.record(z.any())
  }),
  decomposition: z.object({
    trend: z.array(z.any()),
    seasonality: z.array(z.any()),
    residual: z.array(z.any())
  }),
  training_metrics: z.object({
    train_loss: z.array(z.any()),
    val_loss: z.array(z.any())
  })
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FitNBeatsTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'fit_nbeats',
    description: 'Fit N-BEATS model for univariate time series forecasting.',
    category: 'deep_learning',
    libraryDependencies: ['torch', 'pytorch-forecasting', 'lightning']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    if (process.env.ENABLE_DEEP_LEARNING_TOOLS !== '1') {
      throw new MCPToolError(
        ErrorCode.INVALID_PARAMETER,
        'Deep learning tools are disabled.',
        'Set ENABLE_DEEP_LEARNING_TOOLS=1 and install Python extras: python -m pip install -e ".[deep_learning]"'
      );
    }
    return await context.executor.execute<Result>('deep_learning', 'fit_nbeats', params);
  }
}

