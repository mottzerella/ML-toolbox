import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ParamsSchema = z.object({
  dataframe_name: z.string(),
  columns: z.array(z.string()),
  n_states: z.number().int().positive().optional(),
  covariance_type: z.enum(['spherical', 'diag', 'full', 'tied']).optional(),
  n_iter: z.number().int().positive().optional(),
  select_states: z.boolean().optional()
});

const ResultSchema = z.object({
  n_states: z.number().int(),
  state_means: z.array(z.array(z.number())),
  state_covariances: z.array(z.any()),
  transition_matrix: z.array(z.array(z.number())),
  stationary_distribution: z.array(z.number()),
  state_sequence: z.array(z.number().int()),
  state_probabilities: z.array(z.array(z.number())),
  current_state: z.number().int(),
  model_selection: z.object({ aic: z.number(), bic: z.number() }),
  interpretation: z.record(z.any())
});

type Params = z.infer<typeof ParamsSchema>;
type Result = z.infer<typeof ResultSchema>;

export class FitHiddenMarkovModelTool extends BaseTool<Params, Result> {
  metadata: ToolMetadata = {
    name: 'fit_hidden_markov_model',
    description: 'Fit Hidden Markov Model to detect latent market regimes.',
    category: 'regime',
    libraryDependencies: ['hmmlearn', 'numpy']
  };

  inputSchema = ParamsSchema;
  outputSchema = ResultSchema;

  async execute(params: Params, context: ToolContext): Promise<Result> {
    return await context.executor.execute<Result>('regime', 'fit_hidden_markov_model', params);
  }
}

