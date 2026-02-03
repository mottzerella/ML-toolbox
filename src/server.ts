import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';
import { loadConfig, type Config } from './config.js';
import { createLogger, type Logger } from './utils/logger.js';
import { MCPToolError, ErrorCode } from './utils/errors.js';
import { DataFrameRegistry } from './session/dataframe-registry.js';
import { PythonExecutor } from './bridge/python-executor.js';
import { toolRegistry } from './tools/index.js';

export class MLAnalysisMCPServer {
  private readonly server: Server;
  private readonly config: Config;
  private readonly logger: Logger;
  private readonly registry: DataFrameRegistry;
  private readonly executor: PythonExecutor;

  constructor() {
    this.config = loadConfig();
    this.logger = createLogger(this.config);
    this.registry = new DataFrameRegistry(this.config, this.logger);
    this.executor = new PythonExecutor(this.config, this.logger);

    this.server = new Server(
      { name: 'ml-analysis-mcp', version: '1.0.0' },
      { capabilities: { tools: {} } }
    );

    this.setupHandlers();
  }

  private toMcpTextResult(result: unknown) {
    return {
      content: [{ type: 'text', text: JSON.stringify(result, null, 2) }]
    };
  }

  private toMcpErrorResult(err: unknown) {
    if (err instanceof MCPToolError) {
      return {
        content: [{ type: 'text', text: JSON.stringify(err.toResponse(), null, 2) }],
        isError: true
      };
    }

    const fallback = {
      success: false,
      error: {
        code: ErrorCode.UNKNOWN_ERROR,
        message: err instanceof Error ? err.message : 'Unknown error'
      }
    };

    return {
      content: [{ type: 'text', text: JSON.stringify(fallback, null, 2) }],
      isError: true
    };
  }

  private setupHandlers(): void {
    this.server.setRequestHandler(ListToolsRequestSchema, async () => {
      this.logger.debug('Listing tools');
      return { tools: toolRegistry.getMCPTools() };
    });

    this.server.setRequestHandler(CallToolRequestSchema, async (request) => {
      const { name, arguments: args } = request.params;
      this.logger.info(`Executing tool: ${name}`, { args });

      try {
        const result = await toolRegistry.executeTool(name, args, {
          registry: this.registry,
          executor: this.executor,
          logger: this.logger
        });

        return this.toMcpTextResult(result);
      } catch (err) {
        this.logger.error(`Tool execution failed: ${name}`, { error: err });
        return this.toMcpErrorResult(err);
      }
    });
  }

  async start(): Promise<void> {
    if (this.config.transport !== 'stdio') {
      throw new Error('Only STDIO transport is supported in this iteration.');
    }

    const transport = new StdioServerTransport();
    await this.server.connect(transport);
    this.logger.info('Connected via STDIO transport');
  }
}

