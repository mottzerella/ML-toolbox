import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ProfileDatasetParamsSchema = z.object({
  name: z.string(),
  minimal: z.boolean().optional(),
  output_format: z.enum(['json', 'html']).optional()
});

const ProfileDatasetResultSchema = z.object({
  overview: z.object({
    rows: z.number(),
    columns: z.number(),
    missing_cells: z.number(),
    missing_pct: z.number(),
    duplicate_rows: z.number(),
    memory_mb: z.number()
  }),
  column_profiles: z.array(z.record(z.any())),
  warnings: z.array(z.string()),
  recommendations: z.array(z.string())
});

type ProfileDatasetParams = z.infer<typeof ProfileDatasetParamsSchema>;
type ProfileDatasetResult = z.infer<typeof ProfileDatasetResultSchema>;

export class ProfileDatasetTool extends BaseTool<ProfileDatasetParams, ProfileDatasetResult> {
  metadata: ToolMetadata = {
    name: 'profile_dataset',
    description: 'Generate a compact automated profiling report for a dataset.',
    category: 'eda',
    libraryDependencies: ['pandas']
  };

  inputSchema = ProfileDatasetParamsSchema;
  outputSchema = ProfileDatasetResultSchema;

  async execute(params: ProfileDatasetParams, context: ToolContext): Promise<ProfileDatasetResult> {
    return await context.executor.execute<ProfileDatasetResult>('eda', 'profile_dataset', params);
  }
}

