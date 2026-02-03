# Implementation Plan: ML Analysis MCP Server

## Overview

This document provides a comprehensive, step-by-step implementation plan for building the Machine Learning Data Analysis MCP Server using Node.js 22. The plan is organized into phases, with detailed tasks, code structure, and technical specifications.

---

## Technology Stack

### Core Runtime
- **Node.js 22.x** - LTS version with native ESM support
- **TypeScript 5.4+** - Type safety and better tooling
- **pnpm** - Fast, disk-space efficient package manager

### MCP Protocol
- **@modelcontextprotocol/sdk** - Official MCP TypeScript SDK
- Supports both STDIO and HTTP/SSE transports

### Python Bridge
- **python-shell** - Node.js to Python IPC
- **Python 3.11+** - Data science runtime

### Python Dependencies
- **pandas** (2.2+) - Data manipulation
- **numpy** (1.26+) - Numerical computing
- **scipy** (1.12+) - Statistical functions
- **scikit-learn** (1.4+) - Machine learning
- **statsmodels** (0.14+) - Statistical models and tests
- **matplotlib** (3.8+) - Plotting
- **seaborn** (0.13+) - Statistical visualization
- **pmdarima** (2.0+) - Auto ARIMA
- **prophet** (1.1+) - Time series forecasting (optional)

---

## Project Structure

```
ml-analysis-mcp-server/
├── package.json
├── pnpm-lock.yaml
├── tsconfig.json
├── .env.example
├── .gitignore
├── README.md
├── DESIGN.md
│
├── src/
│   ├── index.ts                    # Entry point
│   ├── server.ts                   # MCP server setup
│   ├── config.ts                   # Configuration management
│   │
│   ├── transport/
│   │   ├── stdio.ts                # STDIO transport handler
│   │   └── http.ts                 # HTTP/SSE transport handler
│   │
│   ├── session/
│   │   ├── manager.ts              # Session lifecycle management
│   │   ├── dataframe-registry.ts   # DataFrame storage
│   │   └── types.ts                # Session type definitions
│   │
│   ├── bridge/
│   │   ├── python-executor.ts      # Python process management
│   │   ├── serialization.ts        # Data serialization (Arrow/JSON)
│   │   └── pool.ts                 # Python process pool
│   │
│   ├── tools/
│   │   ├── index.ts                # Tool registry and discovery
│   │   ├── base.ts                 # Base tool class
│   │   │
│   │   ├── data-prep/
│   │   │   ├── load-data.ts
│   │   │   ├── get-data-info.ts
│   │   │   ├── clean-missing.ts
│   │   │   ├── handle-outliers.ts
│   │   │   ├── transform-columns.ts
│   │   │   ├── compute-returns.ts
│   │   │   ├── compute-rolling.ts
│   │   │   └── filter-data.ts
│   │   │
│   │   ├── eda/
│   │   │   ├── summarize-stats.ts
│   │   │   ├── value-counts.ts
│   │   │   ├── correlation-matrix.ts
│   │   │   ├── plot-distribution.ts
│   │   │   ├── plot-boxplot.ts
│   │   │   ├── plot-scatter.ts
│   │   │   ├── plot-heatmap.ts
│   │   │   ├── plot-timeseries.ts
│   │   │   └── profile-dataset.ts
│   │   │
│   │   ├── statistics/
│   │   │   ├── correlation-significance.ts
│   │   │   ├── t-test.ts
│   │   │   ├── anova.ts
│   │   │   ├── chi-square.ts
│   │   │   ├── covariance.ts
│   │   │   ├── feature-importance.ts
│   │   │   ├── cluster-analysis.ts
│   │   │   └── pca-analysis.ts
│   │   │
│   │   ├── timeseries/
│   │   │   ├── test-stationarity.ts
│   │   │   ├── seasonal-decompose.ts
│   │   │   ├── plot-acf-pacf.ts
│   │   │   ├── fit-arima.ts
│   │   │   ├── fit-prophet.ts
│   │   │   ├── compute-volatility.ts
│   │   │   ├── rolling-correlation.ts
│   │   │   ├── test-cointegration.ts
│   │   │   ├── detect-anomalies.ts
│   │   │   └── difference-series.ts
│   │   │
│   │   └── session/
│   │       ├── list-dataframes.ts
│   │       ├── preview-data.ts
│   │       ├── drop-dataframe.ts
│   │       └── export-data.ts
│   │
│   ├── schemas/
│   │   ├── common.ts               # Shared JSON schemas
│   │   └── tools/                  # Per-tool schemas
│   │
│   └── utils/
│       ├── logger.ts               # Structured logging
│       ├── errors.ts               # Error types and handling
│       ├── validation.ts           # Parameter validation
│       └── interpretation.ts       # Statistical interpretation helpers
│
├── python/
│   ├── requirements.txt
│   ├── setup.py
│   │
│   ├── ml_mcp/
│   │   ├── __init__.py
│   │   ├── executor.py             # Main execution entry point
│   │   ├── registry.py             # DataFrame registry
│   │   │
│   │   ├── handlers/
│   │   │   ├── __init__.py
│   │   │   ├── data_prep.py
│   │   │   ├── eda.py
│   │   │   ├── statistics.py
│   │   │   └── timeseries.py
│   │   │
│   │   └── utils/
│   │       ├── __init__.py
│   │       ├── serialization.py
│   │       ├── plotting.py
│   │       └── interpretation.py
│
├── scripts/
│   ├── setup.sh                    # Development setup
│   ├── test-connection.ts          # Connection test utility
│   └── generate-schemas.ts         # Schema generation
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
└── dist/                           # Compiled output
```

---

## Phase 1: Project Foundation (Week 1)

### 1.1 Initialize Node.js Project

```bash
mkdir ml-analysis-mcp-server
cd ml-analysis-mcp-server
pnpm init
```

### 1.2 Configure TypeScript

**tsconfig.json**:
```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "lib": ["ES2022"],
    "outDir": "./dist",
    "rootDir": "./src",
    "strict": true,
    "esModuleInterop": true,
    "skipLibCheck": true,
    "forceConsistentCasingInFileNames": true,
    "declaration": true,
    "declarationMap": true,
    "sourceMap": true,
    "resolveJsonModule": true,
    "types": ["node"]
  },
  "include": ["src/**/*"],
  "exclude": ["node_modules", "dist", "tests"]
}
```

### 1.3 Install Core Dependencies

```bash
# Core MCP and Node dependencies
pnpm add @modelcontextprotocol/sdk zod winston uuid

# Python bridge
pnpm add python-shell

# Development dependencies
pnpm add -D typescript @types/node @types/uuid tsx vitest
```

### 1.4 Create Package Configuration

**package.json** (key sections):
```json
{
  "name": "ml-analysis-mcp-server",
  "version": "1.0.0",
  "type": "module",
  "engines": {
    "node": ">=22.0.0"
  },
  "main": "./dist/index.js",
  "bin": {
    "ml-analysis-mcp": "./dist/index.js"
  },
  "scripts": {
    "build": "tsc",
    "dev": "tsx watch src/index.ts",
    "start": "node dist/index.js",
    "start:stdio": "node dist/index.js --transport=stdio",
    "start:http": "node dist/index.js --transport=http --port=3100",
    "test": "vitest run",
    "test:watch": "vitest",
    "lint": "eslint src/",
    "setup:python": "cd python && pip install -e . && cd ..",
    "schema:generate": "tsx scripts/generate-schemas.ts"
  }
}
```

### 1.5 Set Up Python Environment

**python/requirements.txt**:
```
pandas>=2.2.0
numpy>=1.26.0
scipy>=1.12.0
scikit-learn>=1.4.0
statsmodels>=0.14.0
matplotlib>=3.8.0
seaborn>=0.13.0
pmdarima>=2.0.0
pyarrow>=15.0.0
```

**python/setup.py**:
```python
from setuptools import setup, find_packages

setup(
    name="ml_mcp",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=[
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "scikit-learn>=1.4.0",
        "statsmodels>=0.14.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "pmdarima>=2.0.0",
        "pyarrow>=15.0.0",
    ],
)
```

---

## Phase 2: Core Infrastructure (Week 2)

### 2.1 Configuration Management

**src/config.ts**:
```typescript
import { z } from 'zod';

const ConfigSchema = z.object({
  transport: z.enum(['stdio', 'http']).default('stdio'),
  httpPort: z.number().min(1024).max(65535).default(3100),
  pythonPath: z.string().default('python3'),
  maxSessionMemoryMB: z.number().default(1024),
  plotOutputDir: z.string().default('/tmp/mcp_plots'),
  logLevel: z.enum(['debug', 'info', 'warn', 'error']).default('info'),
  pythonPoolSize: z.number().min(1).max(10).default(2),
  executionTimeoutMs: z.number().default(300000), // 5 minutes
});

export type Config = z.infer<typeof ConfigSchema>;

export function loadConfig(): Config {
  return ConfigSchema.parse({
    transport: process.env.MCP_TRANSPORT,
    httpPort: process.env.MCP_HTTP_PORT ? parseInt(process.env.MCP_HTTP_PORT) : undefined,
    pythonPath: process.env.PYTHON_PATH,
    maxSessionMemoryMB: process.env.MAX_SESSION_MEMORY_MB 
      ? parseInt(process.env.MAX_SESSION_MEMORY_MB) : undefined,
    plotOutputDir: process.env.PLOT_OUTPUT_DIR,
    logLevel: process.env.LOG_LEVEL,
    pythonPoolSize: process.env.PYTHON_POOL_SIZE 
      ? parseInt(process.env.PYTHON_POOL_SIZE) : undefined,
    executionTimeoutMs: process.env.EXECUTION_TIMEOUT_MS
      ? parseInt(process.env.EXECUTION_TIMEOUT_MS) : undefined,
  });
}
```

### 2.2 Logger Setup

**src/utils/logger.ts**:
```typescript
import winston from 'winston';
import { Config } from '../config.js';

export function createLogger(config: Config) {
  return winston.createLogger({
    level: config.logLevel,
    format: winston.format.combine(
      winston.format.timestamp(),
      winston.format.errors({ stack: true }),
      winston.format.json()
    ),
    transports: [
      new winston.transports.Console({
        format: winston.format.combine(
          winston.format.colorize(),
          winston.format.simple()
        )
      })
    ]
  });
}

export type Logger = ReturnType<typeof createLogger>;
```

### 2.3 Error Handling

**src/utils/errors.ts**:
```typescript
export enum ErrorCode {
  DATAFRAME_NOT_FOUND = 'DATAFRAME_NOT_FOUND',
  COLUMN_NOT_FOUND = 'COLUMN_NOT_FOUND',
  INVALID_PARAMETER = 'INVALID_PARAMETER',
  INSUFFICIENT_DATA = 'INSUFFICIENT_DATA',
  COMPUTATION_ERROR = 'COMPUTATION_ERROR',
  FILE_NOT_FOUND = 'FILE_NOT_FOUND',
  FILE_FORMAT_ERROR = 'FILE_FORMAT_ERROR',
  MEMORY_LIMIT = 'MEMORY_LIMIT',
  PYTHON_ERROR = 'PYTHON_ERROR',
  TIMEOUT = 'TIMEOUT',
}

export class MCPToolError extends Error {
  constructor(
    public code: ErrorCode,
    message: string,
    public suggestion?: string
  ) {
    super(message);
    this.name = 'MCPToolError';
  }

  toResponse() {
    return {
      success: false,
      error: {
        code: this.code,
        message: this.message,
        suggestion: this.suggestion,
      }
    };
  }
}
```

### 2.4 Session and DataFrame Registry

**src/session/types.ts**:
```typescript
export interface DataFrameMetadata {
  name: string;
  shape: [number, number];
  columns: string[];
  dtypes: Record<string, string>;
  memoryBytes: number;
  createdAt: Date;
  lastAccessedAt: Date;
}

export interface Session {
  id: string;
  dataframes: Map<string, DataFrameMetadata>;
  totalMemoryBytes: number;
  createdAt: Date;
}
```

**src/session/dataframe-registry.ts**:
```typescript
import { v4 as uuidv4 } from 'uuid';
import { Session, DataFrameMetadata } from './types.js';
import { MCPToolError, ErrorCode } from '../utils/errors.js';
import { Config } from '../config.js';
import { Logger } from '../utils/logger.js';

export class DataFrameRegistry {
  private sessions: Map<string, Session> = new Map();
  private currentSessionId: string;

  constructor(
    private config: Config,
    private logger: Logger
  ) {
    // Create default session
    this.currentSessionId = this.createSession();
  }

  createSession(): string {
    const sessionId = uuidv4();
    this.sessions.set(sessionId, {
      id: sessionId,
      dataframes: new Map(),
      totalMemoryBytes: 0,
      createdAt: new Date(),
    });
    this.logger.info(`Created session: ${sessionId}`);
    return sessionId;
  }

  getCurrentSession(): Session {
    const session = this.sessions.get(this.currentSessionId);
    if (!session) {
      throw new MCPToolError(
        ErrorCode.COMPUTATION_ERROR,
        'No active session',
        'This is an internal error. Please restart the server.'
      );
    }
    return session;
  }

  registerDataFrame(metadata: DataFrameMetadata): void {
    const session = this.getCurrentSession();
    
    // Check memory limits
    const newTotal = session.totalMemoryBytes + metadata.memoryBytes;
    const maxBytes = this.config.maxSessionMemoryMB * 1024 * 1024;
    
    if (newTotal > maxBytes) {
      throw new MCPToolError(
        ErrorCode.MEMORY_LIMIT,
        `Adding DataFrame '${metadata.name}' would exceed session memory limit`,
        `Current usage: ${(session.totalMemoryBytes / 1024 / 1024).toFixed(2)}MB. ` +
        `Limit: ${this.config.maxSessionMemoryMB}MB. ` +
        `Use drop_dataframe to free memory.`
      );
    }

    // If DataFrame with same name exists, remove it first
    if (session.dataframes.has(metadata.name)) {
      this.dropDataFrame(metadata.name);
    }

    session.dataframes.set(metadata.name, metadata);
    session.totalMemoryBytes += metadata.memoryBytes;
    
    this.logger.info(`Registered DataFrame: ${metadata.name} (${metadata.shape[0]}x${metadata.shape[1]})`);
  }

  getDataFrame(name: string): DataFrameMetadata {
    const session = this.getCurrentSession();
    const metadata = session.dataframes.get(name);
    
    if (!metadata) {
      const available = Array.from(session.dataframes.keys());
      throw new MCPToolError(
        ErrorCode.DATAFRAME_NOT_FOUND,
        `DataFrame '${name}' not found in session`,
        available.length > 0 
          ? `Available DataFrames: ${available.join(', ')}`
          : 'No DataFrames loaded. Use load_data to load a dataset.'
      );
    }

    metadata.lastAccessedAt = new Date();
    return metadata;
  }

  dropDataFrame(name: string): number {
    const session = this.getCurrentSession();
    const metadata = session.dataframes.get(name);
    
    if (!metadata) {
      throw new MCPToolError(
        ErrorCode.DATAFRAME_NOT_FOUND,
        `DataFrame '${name}' not found`,
        'Use list_dataframes to see available DataFrames.'
      );
    }

    session.dataframes.delete(name);
    session.totalMemoryBytes -= metadata.memoryBytes;
    
    this.logger.info(`Dropped DataFrame: ${name}`);
    return metadata.memoryBytes;
  }

  listDataFrames(): DataFrameMetadata[] {
    return Array.from(this.getCurrentSession().dataframes.values());
  }

  hasDataFrame(name: string): boolean {
    return this.getCurrentSession().dataframes.has(name);
  }
}
```

### 2.5 Python Bridge

**src/bridge/python-executor.ts**:
```typescript
import { PythonShell, Options } from 'python-shell';
import path from 'path';
import { fileURLToPath } from 'url';
import { Config } from '../config.js';
import { Logger } from '../utils/logger.js';
import { MCPToolError, ErrorCode } from '../utils/errors.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

interface PythonResult<T> {
  success: boolean;
  data?: T;
  error?: {
    type: string;
    message: string;
    traceback?: string;
  };
}

export class PythonExecutor {
  private pythonPath: string;
  private scriptPath: string;

  constructor(
    private config: Config,
    private logger: Logger
  ) {
    this.pythonPath = config.pythonPath;
    this.scriptPath = path.resolve(__dirname, '../../python/ml_mcp/executor.py');
  }

  async execute<T>(
    handler: string,
    method: string,
    params: Record<string, unknown>
  ): Promise<T> {
    const options: Options = {
      mode: 'json',
      pythonPath: this.pythonPath,
      pythonOptions: ['-u'], // unbuffered
      scriptPath: path.dirname(this.scriptPath),
      args: [JSON.stringify({
        handler,
        method,
        params,
      })],
    };

    this.logger.debug(`Executing Python: ${handler}.${method}`, { params });

    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        reject(new MCPToolError(
          ErrorCode.TIMEOUT,
          `Operation timed out after ${this.config.executionTimeoutMs}ms`,
          'The operation took too long. Try with a smaller dataset or simpler parameters.'
        ));
      }, this.config.executionTimeoutMs);

      PythonShell.run('executor.py', options)
        .then((results) => {
          clearTimeout(timeout);
          
          if (!results || results.length === 0) {
            reject(new MCPToolError(
              ErrorCode.PYTHON_ERROR,
              'Python returned no results',
              'This may indicate a crash in the Python process.'
            ));
            return;
          }

          const result = results[0] as PythonResult<T>;
          
          if (!result.success) {
            reject(new MCPToolError(
              ErrorCode.PYTHON_ERROR,
              result.error?.message || 'Unknown Python error',
              result.error?.traceback
            ));
            return;
          }

          resolve(result.data as T);
        })
        .catch((err) => {
          clearTimeout(timeout);
          this.logger.error('Python execution failed', { error: err });
          reject(new MCPToolError(
            ErrorCode.PYTHON_ERROR,
            `Python execution failed: ${err.message}`,
            'Check that Python dependencies are installed correctly.'
          ));
        });
    });
  }
}
```

---

## Phase 3: Tool Framework (Week 3)

### 3.1 Base Tool Class

**src/tools/base.ts**:
```typescript
import { z } from 'zod';
import { DataFrameRegistry } from '../session/dataframe-registry.js';
import { PythonExecutor } from '../bridge/python-executor.js';
import { Logger } from '../utils/logger.js';
import { MCPToolError } from '../utils/errors.js';

export interface ToolMetadata {
  name: string;
  description: string;
  category: string;
  libraryDependencies: string[];
  exampleUsage?: string;
  relatedTools?: string[];
  considerations?: string[];
}

export interface ToolDefinition<TParams, TResult> {
  metadata: ToolMetadata;
  inputSchema: z.ZodSchema<TParams>;
  outputSchema: z.ZodSchema<TResult>;
  execute(params: TParams, context: ToolContext): Promise<TResult>;
}

export interface ToolContext {
  registry: DataFrameRegistry;
  executor: PythonExecutor;
  logger: Logger;
}

export abstract class BaseTool<TParams, TResult> implements ToolDefinition<TParams, TResult> {
  abstract metadata: ToolMetadata;
  abstract inputSchema: z.ZodSchema<TParams>;
  abstract outputSchema: z.ZodSchema<TResult>;

  abstract execute(params: TParams, context: ToolContext): Promise<TResult>;

  // Convert to MCP tool format
  toMCPTool() {
    return {
      name: this.metadata.name,
      description: this.buildDescription(),
      inputSchema: {
        type: 'object' as const,
        properties: this.getSchemaProperties(),
        required: this.getRequiredProperties(),
      },
    };
  }

  private buildDescription(): string {
    const parts = [this.metadata.description];
    
    if (this.metadata.libraryDependencies.length > 0) {
      parts.push(`\n\nPython Libraries: ${this.metadata.libraryDependencies.join(', ')}`);
    }
    
    if (this.metadata.considerations && this.metadata.considerations.length > 0) {
      parts.push(`\n\nConsiderations:\n${this.metadata.considerations.map(c => `- ${c}`).join('\n')}`);
    }
    
    if (this.metadata.relatedTools && this.metadata.relatedTools.length > 0) {
      parts.push(`\n\nRelated tools: ${this.metadata.relatedTools.join(', ')}`);
    }

    return parts.join('');
  }

  private getSchemaProperties(): Record<string, unknown> {
    const shape = (this.inputSchema as z.ZodObject<z.ZodRawShape>).shape;
    const properties: Record<string, unknown> = {};
    
    for (const [key, schema] of Object.entries(shape)) {
      properties[key] = this.zodToJsonSchema(schema as z.ZodTypeAny);
    }
    
    return properties;
  }

  private getRequiredProperties(): string[] {
    const shape = (this.inputSchema as z.ZodObject<z.ZodRawShape>).shape;
    const required: string[] = [];
    
    for (const [key, schema] of Object.entries(shape)) {
      if (!(schema as z.ZodTypeAny).isOptional()) {
        required.push(key);
      }
    }
    
    return required;
  }

  private zodToJsonSchema(schema: z.ZodTypeAny): Record<string, unknown> {
    // Simplified Zod to JSON Schema conversion
    // In production, use zod-to-json-schema library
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
    return { type: 'string' };
  }
}
```

### 3.2 Tool Registry

**src/tools/index.ts**:
```typescript
import { BaseTool, ToolContext } from './base.js';
import { MCPToolError, ErrorCode } from '../utils/errors.js';

// Import all tools
import { LoadDataTool } from './data-prep/load-data.js';
import { GetDataInfoTool } from './data-prep/get-data-info.js';
// ... import all other tools

export class ToolRegistry {
  private tools: Map<string, BaseTool<unknown, unknown>> = new Map();

  constructor() {
    this.registerDefaultTools();
  }

  private registerDefaultTools(): void {
    // Data Preparation
    this.register(new LoadDataTool());
    this.register(new GetDataInfoTool());
    // ... register all other tools
  }

  register(tool: BaseTool<unknown, unknown>): void {
    if (this.tools.has(tool.metadata.name)) {
      throw new Error(`Tool '${tool.metadata.name}' already registered`);
    }
    this.tools.set(tool.metadata.name, tool);
  }

  getTool(name: string): BaseTool<unknown, unknown> {
    const tool = this.tools.get(name);
    if (!tool) {
      throw new MCPToolError(
        ErrorCode.INVALID_PARAMETER,
        `Unknown tool: ${name}`,
        `Available tools: ${Array.from(this.tools.keys()).join(', ')}`
      );
    }
    return tool;
  }

  getAllTools(): BaseTool<unknown, unknown>[] {
    return Array.from(this.tools.values());
  }

  getMCPTools() {
    return this.getAllTools().map(tool => tool.toMCPTool());
  }

  async executeTool(
    name: string,
    params: unknown,
    context: ToolContext
  ): Promise<unknown> {
    const tool = this.getTool(name);
    
    // Validate input
    const validatedParams = tool.inputSchema.parse(params);
    
    // Execute
    const result = await tool.execute(validatedParams, context);
    
    // Validate output (optional, for debugging)
    tool.outputSchema.parse(result);
    
    return result;
  }

  getToolsByCategory(): Map<string, BaseTool<unknown, unknown>[]> {
    const categories = new Map<string, BaseTool<unknown, unknown>[]>();
    
    for (const tool of this.tools.values()) {
      const category = tool.metadata.category;
      if (!categories.has(category)) {
        categories.set(category, []);
      }
      categories.get(category)!.push(tool);
    }
    
    return categories;
  }
}

export const toolRegistry = new ToolRegistry();
```

### 3.3 Example Tool Implementation

**src/tools/data-prep/load-data.ts**:
```typescript
import { z } from 'zod';
import { BaseTool, ToolMetadata, ToolContext } from '../base.js';

const LoadDataParamsSchema = z.object({
  source: z.string().describe('File path or URL to data source'),
  format: z.enum(['csv', 'excel', 'parquet', 'json']).optional()
    .describe('File format (auto-detected if not provided)'),
  name: z.string().describe('Identifier for this DataFrame in the session'),
  parse_dates: z.array(z.string()).optional()
    .describe('Column names to parse as datetime'),
  index_col: z.string().optional()
    .describe('Column to use as index'),
  nrows: z.number().positive().optional()
    .describe('Limit rows loaded (for sampling large files)'),
});

const LoadDataResultSchema = z.object({
  success: z.boolean(),
  name: z.string(),
  shape: z.tuple([z.number(), z.number()]),
  columns: z.array(z.string()),
  dtypes: z.record(z.string()),
  memory_usage_mb: z.number(),
});

type LoadDataParams = z.infer<typeof LoadDataParamsSchema>;
type LoadDataResult = z.infer<typeof LoadDataResultSchema>;

export class LoadDataTool extends BaseTool<LoadDataParams, LoadDataResult> {
  metadata: ToolMetadata = {
    name: 'load_data',
    description: 
      'Load data from CSV, Excel, Parquet, or JSON into a named DataFrame. ' +
      'The DataFrame will be stored in the session and can be referenced by name in subsequent operations. ' +
      'For large files (>100MB), the tool automatically uses chunked loading via Dask.',
    category: 'data_preparation',
    libraryDependencies: ['pandas', 'dask (for large files)'],
    exampleUsage: 'load_data(source="/data/prices.csv", name="prices", parse_dates=["date"])',
    relatedTools: ['get_data_info', 'preview_data', 'filter_data'],
    considerations: [
      'For very large files, consider using nrows parameter to sample first',
      'parse_dates improves time-series handling but may slow loading',
      'The DataFrame name must be unique in the session',
    ],
  };

  inputSchema = LoadDataParamsSchema;
  outputSchema = LoadDataResultSchema;

  async execute(params: LoadDataParams, context: ToolContext): Promise<LoadDataResult> {
    context.logger.info(`Loading data from: ${params.source}`);

    // Execute in Python
    const result = await context.executor.execute<{
      shape: [number, number];
      columns: string[];
      dtypes: Record<string, string>;
      memory_bytes: number;
    }>('data_prep', 'load_data', {
      source: params.source,
      format: params.format,
      name: params.name,
      parse_dates: params.parse_dates,
      index_col: params.index_col,
      nrows: params.nrows,
    });

    // Register in session
    context.registry.registerDataFrame({
      name: params.name,
      shape: result.shape,
      columns: result.columns,
      dtypes: result.dtypes,
      memoryBytes: result.memory_bytes,
      createdAt: new Date(),
      lastAccessedAt: new Date(),
    });

    return {
      success: true,
      name: params.name,
      shape: result.shape,
      columns: result.columns,
      dtypes: result.dtypes,
      memory_usage_mb: result.memory_bytes / (1024 * 1024),
    };
  }
}
```

---

## Phase 4: Python Handlers (Week 4)

### 4.1 Main Executor

**python/ml_mcp/executor.py**:
```python
#!/usr/bin/env python3
"""
Main execution entry point for the ML MCP Python bridge.
Receives JSON commands from Node.js and routes to appropriate handlers.
"""

import sys
import json
import traceback
from typing import Any, Dict

from .handlers import data_prep, eda, statistics, timeseries
from .registry import dataframe_registry


HANDLERS = {
    'data_prep': data_prep,
    'eda': eda,
    'statistics': statistics,
    'timeseries': timeseries,
}


def execute(command: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a command and return the result."""
    handler_name = command.get('handler')
    method_name = command.get('method')
    params = command.get('params', {})
    
    if handler_name not in HANDLERS:
        return {
            'success': False,
            'error': {
                'type': 'UnknownHandler',
                'message': f"Unknown handler: {handler_name}",
            }
        }
    
    handler = HANDLERS[handler_name]
    
    if not hasattr(handler, method_name):
        return {
            'success': False,
            'error': {
                'type': 'UnknownMethod',
                'message': f"Unknown method: {handler_name}.{method_name}",
            }
        }
    
    try:
        method = getattr(handler, method_name)
        result = method(params, dataframe_registry)
        return {
            'success': True,
            'data': result,
        }
    except Exception as e:
        return {
            'success': False,
            'error': {
                'type': type(e).__name__,
                'message': str(e),
                'traceback': traceback.format_exc(),
            }
        }


def main():
    """Main entry point - reads JSON from stdin, executes, writes JSON to stdout."""
    if len(sys.argv) < 2:
        print(json.dumps({
            'success': False,
            'error': {'type': 'MissingArgument', 'message': 'No command provided'}
        }))
        return
    
    try:
        command = json.loads(sys.argv[1])
        result = execute(command)
        print(json.dumps(result))
    except json.JSONDecodeError as e:
        print(json.dumps({
            'success': False,
            'error': {'type': 'JSONDecodeError', 'message': str(e)}
        }))


if __name__ == '__main__':
    main()
```

### 4.2 DataFrame Registry (Python Side)

**python/ml_mcp/registry.py**:
```python
"""
In-memory DataFrame registry for the Python side.
Maintains DataFrames between calls within a session.
"""

import pandas as pd
from typing import Dict, Optional
import threading


class DataFrameRegistry:
    """Thread-safe DataFrame registry."""
    
    def __init__(self):
        self._dataframes: Dict[str, pd.DataFrame] = {}
        self._lock = threading.RLock()
    
    def set(self, name: str, df: pd.DataFrame) -> None:
        """Store a DataFrame."""
        with self._lock:
            self._dataframes[name] = df
    
    def get(self, name: str) -> pd.DataFrame:
        """Retrieve a DataFrame. Raises KeyError if not found."""
        with self._lock:
            if name not in self._dataframes:
                raise KeyError(f"DataFrame '{name}' not found")
            return self._dataframes[name]
    
    def has(self, name: str) -> bool:
        """Check if DataFrame exists."""
        with self._lock:
            return name in self._dataframes
    
    def drop(self, name: str) -> None:
        """Remove a DataFrame."""
        with self._lock:
            if name in self._dataframes:
                del self._dataframes[name]
    
    def list_names(self) -> list:
        """List all DataFrame names."""
        with self._lock:
            return list(self._dataframes.keys())
    
    def clear(self) -> None:
        """Clear all DataFrames."""
        with self._lock:
            self._dataframes.clear()
    
    def get_info(self, name: str) -> dict:
        """Get metadata about a DataFrame."""
        df = self.get(name)
        return {
            'shape': list(df.shape),
            'columns': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'memory_bytes': int(df.memory_usage(deep=True).sum()),
        }


# Global singleton instance
dataframe_registry = DataFrameRegistry()
```

### 4.3 Data Preparation Handler

**python/ml_mcp/handlers/data_prep.py**:
```python
"""
Data preparation handlers.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, List
from ..registry import DataFrameRegistry


def load_data(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    """Load data from file into registry."""
    source = params['source']
    name = params['name']
    file_format = params.get('format')
    parse_dates = params.get('parse_dates')
    index_col = params.get('index_col')
    nrows = params.get('nrows')
    
    # Auto-detect format if not provided
    if file_format is None:
        path = Path(source)
        suffix = path.suffix.lower()
        format_map = {
            '.csv': 'csv',
            '.xlsx': 'excel',
            '.xls': 'excel',
            '.parquet': 'parquet',
            '.json': 'json',
        }
        file_format = format_map.get(suffix, 'csv')
    
    # Load data
    read_kwargs = {}
    if parse_dates:
        read_kwargs['parse_dates'] = parse_dates
    if index_col:
        read_kwargs['index_col'] = index_col
    if nrows:
        read_kwargs['nrows'] = nrows
    
    if file_format == 'csv':
        df = pd.read_csv(source, **read_kwargs)
    elif file_format == 'excel':
        df = pd.read_excel(source, **read_kwargs)
    elif file_format == 'parquet':
        df = pd.read_parquet(source)
        if parse_dates:
            for col in parse_dates:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col])
    elif file_format == 'json':
        df = pd.read_json(source)
    else:
        raise ValueError(f"Unsupported format: {file_format}")
    
    # Store in registry
    registry.set(name, df)
    
    return registry.get_info(name)


def get_data_info(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    """Get detailed information about a DataFrame."""
    name = params['name']
    df = registry.get(name)
    
    # Build column info
    columns = []
    for col in df.columns:
        missing = int(df[col].isnull().sum())
        columns.append({
            'name': col,
            'dtype': str(df[col].dtype),
            'missing': missing,
            'missing_pct': round(missing / len(df) * 100, 2) if len(df) > 0 else 0,
        })
    
    # Detect if time series
    is_time_series = False
    date_range = None
    
    if isinstance(df.index, pd.DatetimeIndex):
        is_time_series = True
        date_range = {
            'start': str(df.index.min()),
            'end': str(df.index.max()),
        }
    else:
        # Check for datetime columns
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                is_time_series = True
                date_range = {
                    'start': str(df[col].min()),
                    'end': str(df[col].max()),
                }
                break
    
    return {
        'name': name,
        'shape': list(df.shape),
        'columns': columns,
        'memory_usage_mb': round(df.memory_usage(deep=True).sum() / (1024 * 1024), 4),
        'index_type': type(df.index).__name__,
        'is_time_series': is_time_series,
        'date_range': date_range,
    }


def clean_missing_values(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    """Handle missing values in DataFrame."""
    name = params['name']
    strategy = params['strategy']
    columns = params.get('columns')
    fill_value = params.get('fill_value')
    threshold = params.get('threshold')
    
    df = registry.get(name).copy()
    rows_before = len(df)
    
    # Select columns
    if columns is None:
        columns = df.columns.tolist()
    
    columns_affected = []
    
    if strategy == 'drop_rows':
        df = df.dropna(subset=columns)
    elif strategy == 'drop_cols':
        if threshold is not None:
            missing_pct = df[columns].isnull().sum() / len(df) * 100
            cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
            df = df.drop(columns=cols_to_drop)
            columns_affected = cols_to_drop
        else:
            df = df.dropna(axis=1, subset=columns)
    elif strategy == 'fill_mean':
        for col in columns:
            if df[col].dtype in ['float64', 'int64']:
                if df[col].isnull().any():
                    df[col] = df[col].fillna(df[col].mean())
                    columns_affected.append(col)
    elif strategy == 'fill_median':
        for col in columns:
            if df[col].dtype in ['float64', 'int64']:
                if df[col].isnull().any():
                    df[col] = df[col].fillna(df[col].median())
                    columns_affected.append(col)
    elif strategy == 'fill_mode':
        for col in columns:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mode().iloc[0] if len(df[col].mode()) > 0 else np.nan)
                columns_affected.append(col)
    elif strategy == 'fill_value':
        for col in columns:
            if df[col].isnull().any():
                df[col] = df[col].fillna(fill_value)
                columns_affected.append(col)
    elif strategy == 'fill_forward':
        df[columns] = df[columns].ffill()
        columns_affected = [c for c in columns if df[c].isnull().any()]
    elif strategy == 'fill_backward':
        df[columns] = df[columns].bfill()
        columns_affected = [c for c in columns if df[c].isnull().any()]
    elif strategy == 'interpolate':
        for col in columns:
            if df[col].dtype in ['float64', 'int64'] and df[col].isnull().any():
                df[col] = df[col].interpolate()
                columns_affected.append(col)
    
    registry.set(name, df)
    
    return {
        'rows_before': rows_before,
        'rows_after': len(df),
        'rows_affected': rows_before - len(df) if strategy.startswith('drop') else 0,
        'columns_affected': columns_affected,
        'strategy_applied': strategy,
    }


def compute_returns(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    """Calculate returns from price series."""
    name = params['name']
    price_column = params['price_column']
    return_type = params.get('return_type', 'simple')
    periods = params.get('periods', 1)
    result_column = params.get('result_column', f'{price_column}_return')
    
    df = registry.get(name)
    
    if price_column not in df.columns:
        raise KeyError(f"Column '{price_column}' not found in DataFrame")
    
    prices = df[price_column]
    
    if return_type == 'simple':
        returns = prices.pct_change(periods=periods)
    elif return_type == 'log':
        returns = np.log(prices / prices.shift(periods))
    else:
        raise ValueError(f"Unknown return_type: {return_type}")
    
    df[result_column] = returns
    registry.set(name, df)
    
    # Compute statistics
    valid_returns = returns.dropna()
    
    from scipy import stats
    
    return {
        'result_column': result_column,
        'return_type': return_type,
        'periods': periods,
        'stats': {
            'mean': float(valid_returns.mean()),
            'std': float(valid_returns.std()),
            'min': float(valid_returns.min()),
            'max': float(valid_returns.max()),
            'skewness': float(stats.skew(valid_returns)),
            'kurtosis': float(stats.kurtosis(valid_returns)),
        }
    }


# ... Additional handler functions for other data prep tools
```

---

## Phase 5: MCP Server Implementation (Week 5)

### 5.1 Main Server

**src/server.ts**:
```typescript
import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';
import { Config, loadConfig } from './config.js';
import { createLogger, Logger } from './utils/logger.js';
import { DataFrameRegistry } from './session/dataframe-registry.js';
import { PythonExecutor } from './bridge/python-executor.js';
import { toolRegistry } from './tools/index.js';
import { MCPToolError } from './utils/errors.js';

export class MLAnalysisMCPServer {
  private server: Server;
  private config: Config;
  private logger: Logger;
  private registry: DataFrameRegistry;
  private executor: PythonExecutor;

  constructor() {
    this.config = loadConfig();
    this.logger = createLogger(this.config);
    this.registry = new DataFrameRegistry(this.config, this.logger);
    this.executor = new PythonExecutor(this.config, this.logger);
    
    this.server = new Server(
      {
        name: 'ml-analysis-mcp',
        version: '1.0.0',
      },
      {
        capabilities: {
          tools: {},
        },
      }
    );

    this.setupHandlers();
  }

  private setupHandlers(): void {
    // List available tools
    this.server.setRequestHandler(ListToolsRequestSchema, async () => {
      this.logger.debug('Listing tools');
      return {
        tools: toolRegistry.getMCPTools(),
      };
    });

    // Execute tool
    this.server.setRequestHandler(CallToolRequestSchema, async (request) => {
      const { name, arguments: args } = request.params;
      this.logger.info(`Executing tool: ${name}`, { args });

      try {
        const result = await toolRegistry.executeTool(
          name,
          args,
          {
            registry: this.registry,
            executor: this.executor,
            logger: this.logger,
          }
        );

        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify(result, null, 2),
            },
          ],
        };
      } catch (error) {
        this.logger.error(`Tool execution failed: ${name}`, { error });
        
        if (error instanceof MCPToolError) {
          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify(error.toResponse(), null, 2),
              },
            ],
            isError: true,
          };
        }

        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                success: false,
                error: {
                  code: 'UNKNOWN_ERROR',
                  message: error instanceof Error ? error.message : 'Unknown error',
                },
              }, null, 2),
            },
          ],
          isError: true,
        };
      }
    });
  }

  async start(): Promise<void> {
    this.logger.info('Starting ML Analysis MCP Server', {
      transport: this.config.transport,
    });

    if (this.config.transport === 'stdio') {
      const transport = new StdioServerTransport();
      await this.server.connect(transport);
      this.logger.info('Connected via STDIO transport');
    } else {
      // HTTP transport would be implemented here
      throw new Error('HTTP transport not yet implemented');
    }
  }
}
```

### 5.2 Entry Point

**src/index.ts**:
```typescript
#!/usr/bin/env node

import { MLAnalysisMCPServer } from './server.js';

async function main() {
  const server = new MLAnalysisMCPServer();
  
  // Handle shutdown gracefully
  process.on('SIGINT', () => {
    console.error('Shutting down...');
    process.exit(0);
  });
  
  process.on('SIGTERM', () => {
    console.error('Shutting down...');
    process.exit(0);
  });
  
  await server.start();
}

main().catch((error) => {
  console.error('Fatal error:', error);
  process.exit(1);
});
```

---

## Phase 6: Testing (Week 6)

### 6.1 Unit Tests

**tests/unit/tools/load-data.test.ts**:
```typescript
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { LoadDataTool } from '../../../src/tools/data-prep/load-data.js';
import { DataFrameRegistry } from '../../../src/session/dataframe-registry.js';
import { PythonExecutor } from '../../../src/bridge/python-executor.js';

describe('LoadDataTool', () => {
  let tool: LoadDataTool;
  let mockRegistry: DataFrameRegistry;
  let mockExecutor: PythonExecutor;
  let mockLogger: any;

  beforeEach(() => {
    tool = new LoadDataTool();
    mockRegistry = {
      registerDataFrame: vi.fn(),
    } as any;
    mockExecutor = {
      execute: vi.fn(),
    } as any;
    mockLogger = {
      info: vi.fn(),
      debug: vi.fn(),
      error: vi.fn(),
    };
  });

  it('should have correct metadata', () => {
    expect(tool.metadata.name).toBe('load_data');
    expect(tool.metadata.category).toBe('data_preparation');
  });

  it('should validate input parameters', () => {
    const validParams = {
      source: '/path/to/data.csv',
      name: 'test_df',
    };
    
    expect(() => tool.inputSchema.parse(validParams)).not.toThrow();
  });

  it('should reject invalid parameters', () => {
    const invalidParams = {
      source: '/path/to/data.csv',
      // missing required 'name'
    };
    
    expect(() => tool.inputSchema.parse(invalidParams)).toThrow();
  });

  it('should execute successfully', async () => {
    const params = {
      source: '/path/to/data.csv',
      name: 'test_df',
    };

    (mockExecutor.execute as any).mockResolvedValue({
      shape: [100, 5],
      columns: ['a', 'b', 'c', 'd', 'e'],
      dtypes: { a: 'float64', b: 'float64', c: 'int64', d: 'object', e: 'datetime64' },
      memory_bytes: 4000,
    });

    const result = await tool.execute(params, {
      registry: mockRegistry,
      executor: mockExecutor,
      logger: mockLogger,
    });

    expect(result.success).toBe(true);
    expect(result.name).toBe('test_df');
    expect(result.shape).toEqual([100, 5]);
    expect(mockRegistry.registerDataFrame).toHaveBeenCalled();
  });
});
```

### 6.2 Integration Tests

**tests/integration/workflow.test.ts**:
```typescript
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { MLAnalysisMCPServer } from '../../src/server.js';
import { toolRegistry } from '../../src/tools/index.js';

describe('Analysis Workflow Integration', () => {
  let server: MLAnalysisMCPServer;

  beforeAll(async () => {
    // Start server with test config
    process.env.LOG_LEVEL = 'error';
    server = new MLAnalysisMCPServer();
  });

  it('should complete a full analysis workflow', async () => {
    const context = server.getContext(); // Expose for testing

    // 1. Load data
    const loadResult = await toolRegistry.executeTool('load_data', {
      source: './tests/fixtures/sample_prices.csv',
      name: 'prices',
      parse_dates: ['date'],
    }, context);
    expect(loadResult.success).toBe(true);

    // 2. Get info
    const infoResult = await toolRegistry.executeTool('get_data_info', {
      name: 'prices',
    }, context);
    expect(infoResult.shape[0]).toBeGreaterThan(0);

    // 3. Compute returns
    const returnsResult = await toolRegistry.executeTool('compute_returns', {
      name: 'prices',
      price_column: 'close',
    }, context);
    expect(returnsResult.result_column).toBe('close_return');

    // 4. Test stationarity
    const stationarityResult = await toolRegistry.executeTool('test_stationarity', {
      name: 'prices',
      column: 'close_return',
    }, context);
    expect(stationarityResult.p_value).toBeDefined();

    // 5. Compute correlation
    const corrResult = await toolRegistry.executeTool('compute_correlation_matrix', {
      name: 'prices',
    }, context);
    expect(corrResult.matrix).toBeDefined();
  });
});
```

---

## Phase 7: Documentation and Packaging (Week 7)

### 7.1 README.md

```markdown
# ML Analysis MCP Server

A Model Context Protocol (MCP) server that provides AI agents with comprehensive 
machine learning and data analysis capabilities for financial time-series and tabular data.

## Features

- **35+ Analysis Tools** across 5 categories
- **Financial Focus**: Returns, volatility, time-series analysis
- **Cross-LLM Compatible**: Works with Claude, GPT, Gemini
- **Session-Based**: DataFrames persist across tool calls
- **Interpretable Outputs**: Every result includes insights

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/ml-analysis-mcp-server
cd ml-analysis-mcp-server

# Install Node dependencies
pnpm install

# Install Python dependencies
cd python && pip install -e . && cd ..

# Build
pnpm build
```

### Claude Desktop Configuration

Add to `~/.config/claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "ml-analysis": {
      "command": "node",
      "args": ["/path/to/ml-analysis-mcp-server/dist/index.js"]
    }
  }
}
```

### Cursor Configuration

Add to `.cursor/mcp.json`:

```json
{
  "servers": {
    "ml-analysis": {
      "command": "node",
      "args": ["path/to/ml-analysis-mcp-server/dist/index.js"]
    }
  }
}
```

## Tool Categories

### Data Preparation (8 tools)
- `load_data` - Load CSV/Excel/Parquet/JSON
- `get_data_info` - Dataset metadata
- `clean_missing_values` - Handle nulls
- `handle_outliers` - Detect/handle outliers
- `transform_columns` - Scale/encode columns
- `compute_returns` - Financial returns
- `compute_rolling_stats` - Rolling window stats
- `filter_data` - Filter/slice data

### Exploratory Data Analysis (9 tools)
- `summarize_statistics` - Descriptive stats
- `value_counts` - Category distributions
- `compute_correlation_matrix` - Correlations
- `plot_distribution` - Histograms/KDE
- `plot_boxplot` - Box plots
- `plot_scatter` - Scatter plots
- `plot_correlation_heatmap` - Correlation heatmaps
- `plot_time_series` - Time series charts
- `profile_dataset` - Automated profiling

### Statistical Analysis (8 tools)
- `correlation_significance` - Significance tests
- `t_test` - T-tests
- `anova` - ANOVA
- `chi_square_test` - Chi-square tests
- `compute_covariance` - Covariance matrix
- `feature_importance` - Feature importance
- `cluster_analysis` - K-Means clustering
- `pca_analysis` - PCA

### Time Series Analysis (10 tools)
- `test_stationarity` - ADF test
- `seasonal_decompose` - Trend/seasonal decomposition
- `plot_acf_pacf` - Autocorrelation plots
- `fit_arima` - ARIMA forecasting
- `fit_prophet` - Prophet forecasting
- `compute_volatility` - Rolling volatility
- `compute_rolling_correlation` - Rolling correlation
- `test_cointegration` - Cointegration tests
- `detect_anomalies` - Anomaly detection
- `difference_series` - Series differencing

### Session Management (4 tools)
- `list_dataframes` - List loaded DataFrames
- `preview_data` - Preview rows
- `drop_dataframe` - Remove DataFrame
- `export_data` - Export to file

## License

MIT
```

### 7.2 Claude Desktop Extension Bundle

Create a `.mcpb` bundle for one-click installation:

**manifest.json**:
```json
{
  "name": "ML Analysis",
  "version": "1.0.0",
  "description": "Machine Learning and Data Analysis tools for AI agents",
  "author": "Your Organization",
  "repository": "https://github.com/your-org/ml-analysis-mcp-server",
  "runtime": "node",
  "entrypoint": "dist/index.js",
  "icon": "icon.png",
  "categories": ["data-science", "finance", "machine-learning"],
  "tools": 39,
  "requirements": {
    "python": ">=3.11"
  },
  "postInstall": "cd python && pip install -e ."
}
```

---

## Phase 8: Deployment and CI/CD (Week 8)

### 8.1 GitHub Actions Workflow

**.github/workflows/ci.yml**:
```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    
    strategy:
      matrix:
        node-version: [22.x]
        python-version: ['3.11', '3.12']
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Setup Node.js
        uses: actions/setup-node@v4
        with:
          node-version: ${{ matrix.node-version }}
      
      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      
      - name: Install pnpm
        uses: pnpm/action-setup@v3
        with:
          version: 8
      
      - name: Install Node dependencies
        run: pnpm install
      
      - name: Install Python dependencies
        run: |
          cd python
          pip install -e .
          pip install pytest pytest-cov
          cd ..
      
      - name: Build
        run: pnpm build
      
      - name: Run Node tests
        run: pnpm test
      
      - name: Run Python tests
        run: |
          cd python
          pytest tests/ --cov=ml_mcp
          cd ..

  publish:
    needs: test
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Setup Node.js
        uses: actions/setup-node@v4
        with:
          node-version: 22.x
          registry-url: 'https://registry.npmjs.org'
      
      - name: Install pnpm
        uses: pnpm/action-setup@v3
        with:
          version: 8
      
      - name: Install dependencies
        run: pnpm install
      
      - name: Build
        run: pnpm build
      
      - name: Publish to npm
        run: pnpm publish --access public
        env:
          NODE_AUTH_TOKEN: ${{ secrets.NPM_TOKEN }}
```

---

## Implementation Timeline Summary

| Phase | Duration | Deliverables |
|-------|----------|--------------|
| **Phase 1**: Foundation | Week 1 | Project setup, TypeScript config, dependencies |
| **Phase 2**: Core Infrastructure | Week 2 | Config, logging, errors, session management, Python bridge |
| **Phase 3**: Tool Framework | Week 3 | Base tool class, registry, schema validation |
| **Phase 4**: Python Handlers | Week 4 | All 35+ Python handler implementations |
| **Phase 5**: MCP Server | Week 5 | Server implementation, transport handling |
| **Phase 6**: Testing | Week 6 | Unit tests, integration tests, fixtures |
| **Phase 7**: Documentation | Week 7 | README, API docs, extension bundle |
| **Phase 8**: Deployment | Week 8 | CI/CD, npm publish, GitHub release |

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| Python dependency conflicts | Use virtual environment, pin versions |
| Large dataset memory issues | Implement chunking, Dask for large files |
| Cross-platform compatibility | Test on macOS, Linux, Windows |
| Model-specific tool interpretation | Clear descriptions, test with multiple LLMs |
| Security vulnerabilities | Input validation, path sanitization, no eval() |

---

## Success Criteria

1. **Functionality**: All 39 tools execute correctly
2. **Performance**: Tool execution < 5s for typical operations
3. **Compatibility**: Works with Claude Desktop, Cursor, OpenAI Agents
4. **Reliability**: >99% success rate on valid inputs
5. **Documentation**: All tools have clear descriptions and examples
6. **Test Coverage**: >80% code coverage
