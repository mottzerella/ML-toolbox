import { z } from 'zod';
import type { DataFrameRegistry } from '../session/dataframe-registry.js';
import type { PythonExecutor } from '../bridge/python-executor.js';
import type { Logger } from '../utils/logger.js';

export interface ToolMetadata {
  name: string;
  description: string;
  category: string;
  libraryDependencies: string[];
  exampleUsage?: string;
  relatedTools?: string[];
  considerations?: string[];
}

export interface ToolContext {
  registry: DataFrameRegistry;
  executor: PythonExecutor;
  logger: Logger;
}

export abstract class BaseTool<TParams, TResult> {
  abstract metadata: ToolMetadata;
  abstract inputSchema: z.ZodSchema<TParams>;
  abstract outputSchema: z.ZodSchema<TResult>;

  abstract execute(params: TParams, context: ToolContext): Promise<TResult>;

  toMCPTool() {
    return {
      name: this.metadata.name,
      description: this.buildDescription(),
      inputSchema: {
        type: 'object' as const,
        properties: this.getSchemaProperties(),
        required: this.getRequiredProperties()
      }
    };
  }

  private buildDescription(): string {
    const parts = [this.metadata.description];

    if (this.metadata.libraryDependencies.length > 0) {
      parts.push(`\n\nPython Libraries: ${this.metadata.libraryDependencies.join(', ')}`);
    }

    if (this.metadata.considerations && this.metadata.considerations.length > 0) {
      parts.push(`\n\nConsiderations:\n${this.metadata.considerations.map((c) => `- ${c}`).join('\n')}`);
    }

    if (this.metadata.relatedTools && this.metadata.relatedTools.length > 0) {
      parts.push(`\n\nRelated tools: ${this.metadata.relatedTools.join(', ')}`);
    }

    return parts.join('');
  }

  private getSchemaProperties(): Record<string, unknown> {
    const schema = this.inputSchema;
    if (!(schema instanceof z.ZodObject)) {
      return {};
    }

    const shape = schema.shape;
    const properties: Record<string, unknown> = {};

    for (const [key, childSchema] of Object.entries(shape)) {
      properties[key] = this.zodToJsonSchema(childSchema as z.ZodTypeAny);
    }

    return properties;
  }

  private getRequiredProperties(): string[] {
    const schema = this.inputSchema;
    if (!(schema instanceof z.ZodObject)) {
      return [];
    }

    const shape = schema.shape;
    const required: string[] = [];

    for (const [key, childSchema] of Object.entries(shape)) {
      if (!(childSchema as z.ZodTypeAny).isOptional()) {
        required.push(key);
      }
    }

    return required;
  }

  private zodToJsonSchema(schema: z.ZodTypeAny): Record<string, unknown> {
    // Minimal conversion for MCP tool registration.
    if (schema instanceof z.ZodString) {
      return { type: 'string' };
    }
    if (schema instanceof z.ZodNumber) {
      return { type: 'number' };
    }
    if (schema instanceof z.ZodBoolean) {
      return { type: 'boolean' };
    }
    if (schema instanceof z.ZodArray) {
      return { type: 'array', items: this.zodToJsonSchema(schema.element) };
    }
    if (schema instanceof z.ZodEnum) {
      return { type: 'string', enum: schema.options };
    }
    if (schema instanceof z.ZodOptional) {
      return this.zodToJsonSchema(schema.unwrap());
    }
    if (schema instanceof z.ZodObject) {
      const props: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(schema.shape)) {
        props[k] = this.zodToJsonSchema(v as z.ZodTypeAny);
      }
      return { type: 'object', properties: props };
    }

    return { type: 'string' };
  }
}

