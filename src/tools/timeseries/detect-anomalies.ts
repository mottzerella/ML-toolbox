import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  name: z.string(),
  column: z.string(),
  method: z.enum(['zscore', 'iqr', 'isolation_forest', 'rolling_zscore']).optional(),
  threshold: z.number().optional(),
  window: z.number().int().positive().optional(),
  contamination: z.number().optional()
});

const ResultSchema = z.object({
  method: z.string(),
  anomalies_detected: z.number(),
  anomaly_indices: z.array(z.any()),
  anomaly_dates: z.array(z.any()),
  anomaly_values: z.array(z.number()),
  anomaly_column_created: z.string(),
  interpretation: z.string()
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class DetectAnomaliesTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'detect_anomalies',
    description: 'Detect anomalies/outliers in time series data.',
    category: 'timeseries',
    libraryDependencies: ['pandas', 'numpy', 'scikit-learn']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('timeseries', 'detect_anomalies', params);
  }
}

