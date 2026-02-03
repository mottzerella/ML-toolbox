import { z } from 'zod';
import { BaseTool, type ToolContext, type ToolMetadata } from '../base.js';

const ConditionSchema = z.object({
  column: z.string(),
  operator: z.enum([
    '==',
    '!=',
    '>',
    '>=',
    '<',
    '<=',
    'in',
    'not_in',
    'contains',
    'startswith',
    'endswith'
  ]),
  value: z.any()
});

const FilterRowsSchema = z
  .object({
    start: z.number().int().nonnegative().optional(),
    end: z.number().int().nonnegative().optional(),
    head: z.number().int().positive().optional(),
    tail: z.number().int().positive().optional()
  })
  .refine((v) => {
    const modes = [v.head !== undefined, v.tail !== undefined, v.start !== undefined || v.end !== undefined].filter(
      Boolean
    );
    return modes.length <= 1;
  }, 'Specify only one of head, tail, or start/end');

const FilterDataParamsSchema = z.object({
  name: z.string(),
  conditions: z.array(ConditionSchema).optional(),
  date_range: z
    .object({
      start: z.string().optional(),
      end: z.string().optional()
    })
    .optional(),
  rows: FilterRowsSchema.optional(),
  columns: z.array(z.string()).optional(),
  save_as: z.string().optional()
});

const FilterDataResultSchema = z.object({
  rows_before: z.number(),
  rows_after: z.number(),
  conditions_applied: z.number(),
  saved_as: z.string().nullable()
});

type FilterDataParams = z.infer<typeof FilterDataParamsSchema>;
type FilterDataResult = z.infer<typeof FilterDataResultSchema>;

export class FilterDataTool extends BaseTool<FilterDataParams, FilterDataResult> {
  metadata: ToolMetadata = {
    name: 'filter_data',
    description: 'Filter/slice a DataFrame by conditions, date ranges, row windows, and column selection.',
    category: 'data_preparation',
    libraryDependencies: ['pandas'],
    relatedTools: ['preview_data', 'export_data']
  };

  inputSchema = FilterDataParamsSchema;
  outputSchema = FilterDataResultSchema;

  async execute(params: FilterDataParams, context: ToolContext): Promise<FilterDataResult> {
    const result = await context.executor.execute<FilterDataResult>('data_prep', 'filter_data', params);

    // If save_as not provided, original df updated; refresh metadata for the name that was affected.
    const affectedName = params.save_as ?? params.name;
    const info = await context.executor.execute<{
      shape: [number, number];
      columns: { name: string; dtype: string }[];
      memory_usage_mb: number;
    }>('data_prep', 'get_data_info', { name: affectedName });

    context.registry.registerDataFrame({
      name: affectedName,
      shape: info.shape,
      columns: info.columns.map((c) => c.name),
      dtypes: Object.fromEntries(info.columns.map((c) => [c.name, c.dtype])),
      memoryBytes: Math.round(info.memory_usage_mb * 1024 * 1024),
      createdAt: new Date(),
      lastAccessedAt: new Date()
    });

    return result;
  }
}

