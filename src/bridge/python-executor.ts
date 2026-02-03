import { PythonShell, type Options } from 'python-shell';
import { randomUUID } from 'crypto';
import path from 'path';
import { fileURLToPath } from 'url';
import fs from 'fs';
import type { Config } from '../config.js';
import type { Logger } from '../utils/logger.js';
import { MCPToolError, ErrorCode } from '../utils/errors.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

type PythonErrorPayload = {
  type: string;
  message: string;
  traceback?: string;
};

type PythonResult<T> =
  | { success: true; data: T }
  | { success: false; error: PythonErrorPayload };

export class PythonExecutor {
  private readonly pythonPath: string;
  private readonly executorScriptPath: string;
  private shell: PythonShell;
  private readonly pending = new Map<
    string,
    {
      payload: Record<string, unknown>;
      resolve: (value: unknown) => void;
      reject: (err: unknown) => void;
      timeout: NodeJS.Timeout | null;
    }
  >();
  private readonly queue: string[] = [];
  private inflightId: string | null = null;

  constructor(
    private readonly config: Config,
    private readonly logger: Logger
  ) {
    this.pythonPath = config.pythonPath;
    this.executorScriptPath = path.resolve(__dirname, '../../python/ml_mcp/executor.py');

    if (!fs.existsSync(this.executorScriptPath)) {
      throw new MCPToolError(
        ErrorCode.FILE_NOT_FOUND,
        `Python executor not found at: ${this.executorScriptPath}`,
        'Ensure the repository contains python/ml_mcp/executor.py'
      );
    }

    this.shell = this.startShell();
  }

  private startShell(): PythonShell {
    const safeJsonLineParser = (line: string) => {
      try {
        return JSON.parse(line);
      } catch (err) {
        return {
          __parseError: true,
          raw: line,
          message: err instanceof Error ? err.message : String(err)
        };
      }
    };

    const options: Options = {
      mode: 'json',
      pythonPath: this.pythonPath,
      pythonOptions: ['-u'],
      scriptPath: path.dirname(this.executorScriptPath),
      args: [],
      parser: safeJsonLineParser
    };

    const shell = new PythonShell('executor.py', options);

    shell.on('message', (msg: unknown) => {
      const maybe = msg as {
        id?: unknown;
        success?: unknown;
        data?: unknown;
        error?: unknown;
        __parseError?: unknown;
        raw?: unknown;
        message?: unknown;
      };

      if (maybe && (maybe as any).__parseError === true) {
        const raw = typeof maybe.raw === 'string' ? maybe.raw : '';
        const message = typeof maybe.message === 'string' ? maybe.message : 'Invalid JSON from Python process';

        this.logger.error('Invalid JSON from Python process', { message, raw });
        this.rejectAllPending(
          new MCPToolError(
            ErrorCode.PYTHON_ERROR,
            'Invalid JSON from Python process',
            `Parser error: ${message}\nRaw line: ${raw}`
          )
        );

        this.restartShell();
        return;
      }

      const id = typeof maybe?.id === 'string' ? maybe.id : null;
      if (!id) {
        this.logger.warn('Received Python message without request id', { msg });
        return;
      }

      const pending = this.pending.get(id);
      if (!pending) {
        this.logger.warn('Received Python message for unknown request id', { id, msg });
        return;
      }

      if (pending.timeout) clearTimeout(pending.timeout);
      this.pending.delete(id);
      if (this.inflightId === id) this.inflightId = null;

      const result = msg as PythonResult<unknown> & { id: string };
      if (!result.success) {
        pending.reject(
          new MCPToolError(
            ErrorCode.PYTHON_ERROR,
            (result as any).error?.message || 'Unknown Python error',
            (result as any).error?.traceback
          )
        );
        this.pumpQueue();
        return;
      }

      pending.resolve((result as any).data);
      this.pumpQueue();
    });

    shell.on('pythonError', (err: unknown) => {
      this.logger.error('Python process error', { error: err });
      this.rejectAllPending(
        new MCPToolError(
          ErrorCode.PYTHON_ERROR,
          err instanceof Error ? err.message : 'Python process error',
          'Python process emitted an error.'
        )
      );
      this.restartShell();
    });

    shell.on('error', (err: unknown) => {
      this.logger.error('Python shell error', { error: err });
      this.rejectAllPending(
        new MCPToolError(
          ErrorCode.PYTHON_ERROR,
          err instanceof Error ? err.message : 'Python shell error',
          'Python shell emitted an error.'
        )
      );
      this.restartShell();
    });

    shell.on('close', () => {
      this.logger.error('Python process closed unexpectedly');
      this.rejectAllPending(
        new MCPToolError(
          ErrorCode.PYTHON_ERROR,
          'Python process closed unexpectedly',
          'Restart the MCP server.'
        )
      );
      this.restartShell();
    });

    return shell;
  }

  private restartShell() {
    try {
      this.shell.kill();
    } catch {
      // ignore
    }
    this.shell = this.startShell();
  }

  private pumpQueue() {
    if (this.inflightId) return;
    const nextId = this.queue.shift();
    if (!nextId) return;

    const pending = this.pending.get(nextId);
    if (!pending) {
      this.pumpQueue();
      return;
    }

    this.inflightId = nextId;
    pending.timeout = setTimeout(() => {
      this.pending.delete(nextId);
      if (this.inflightId === nextId) this.inflightId = null;
      pending.reject(
        new MCPToolError(
          ErrorCode.TIMEOUT,
          `Operation timed out after ${this.config.executionTimeoutMs}ms`,
          'The operation took too long. Try with a smaller dataset or simpler parameters.'
        )
      );
      this.pumpQueue();
    }, this.config.executionTimeoutMs);

    try {
      this.shell.send(pending.payload);
    } catch (err: unknown) {
      if (pending.timeout) clearTimeout(pending.timeout);
      this.pending.delete(nextId);
      if (this.inflightId === nextId) this.inflightId = null;
      const message = err instanceof Error ? err.message : 'Unknown PythonShell error';
      pending.reject(
        new MCPToolError(
          ErrorCode.PYTHON_ERROR,
          `Python execution failed: ${message}`,
          'Check that Python dependencies are installed correctly (in a venv) and PYTHON_PATH is valid.'
        )
      );
      this.pumpQueue();
    }
  }

  private rejectAllPending(err: MCPToolError) {
    for (const [, pending] of this.pending) {
      if (pending.timeout) clearTimeout(pending.timeout);
      pending.reject(err);
    }
    this.pending.clear();
    this.queue.length = 0;
    this.inflightId = null;
  }

  async execute<T>(
    handler: string,
    method: string,
    params: Record<string, unknown>
  ): Promise<T> {
    const id = randomUUID();
    const argsPayload = {
      id,
      handler,
      method,
      params
    };

    this.logger.debug(`Executing Python: ${handler}.${method}`, { params });

    return await new Promise<T>((resolve, reject) => {
      this.pending.set(id, { payload: argsPayload, resolve: resolve as any, reject, timeout: null });
      this.queue.push(id);
      this.pumpQueue();
    });
  }

  close(): void {
    this.shell.end(() => undefined);
  }
}

