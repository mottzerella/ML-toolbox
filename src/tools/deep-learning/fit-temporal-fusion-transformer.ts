import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';
import { MCPToolError, ErrorCode } from '../../utils/errors.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  target_column: z.string(),
  time_column: z.string(),
  group_columns: z.array(z.string()).optional(),
  time_varying_known_columns: z.array(z.string()).optional(),
  time_varying_unknown_columns: z.array(z.string()).optional(),
  static_columns: z.array(z.string()).optional(),
  max_encoder_length: z.number().int().positive().optional(),
  max_prediction_length: z.number().int().positive().optional(),
  hidden_size: z.number().int().positive().optional(),
  attention_head_size: z.number().int().positive().optional(),
  dropout: z.number().optional(),
  learning_rate: z.number().optional(),
  max_epochs: z.number().int().positive().optional(),
  early_stopping_patience: z.number().int().positive().optional(),
  quantiles: z.array(z.number()).optional()
});

const ResultSchema = z.object({
  predictions: z.object({
    point_forecast: z.array(z.number()),
    lower_bound: z.array(z.number()),
    upper_bound: z.array(z.number()),
    quantile_forecasts: z.record(z.any())
  }),
  feature_importance: z.object({
    encoder_importance: z.record(z.any()),
    decoder_importance: z.record(z.any()),
    static_importance: z.record(z.any())
  }),
  attention_weights: z.record(z.any()),
  training_metrics: z.object({
    train_loss: z.array(z.any()),
    val_loss: z.array(z.any()),
    best_epoch: z.number().int()
  }),
  model_path: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FitTemporalFusionTransformerTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'fit_temporal_fusion_transformer',
    description: 'Fit Temporal Fusion Transformer for multi-horizon forecasting.',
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
    return await context.executor.execute<Result>('deep_learning', 'fit_temporal_fusion_transformer', params);
  }
}

