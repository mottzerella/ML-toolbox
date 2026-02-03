import { z } from 'zod';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const ConfigSchema = z.object({
  transport: z.enum(['stdio', 'http']).default('stdio'),
  httpPort: z.number().min(1024).max(65535).default(3100),
  pythonPath: z.string().default('python3'),
  maxSessionMemoryMB: z.number().int().positive().default(1024),
  plotOutputDir: z.string().default('/tmp/mcp_plots'),
  logLevel: z.enum(['debug', 'info', 'warn', 'error']).default('info'),
  pythonPoolSize: z.number().int().min(1).max(10).default(2),
  executionTimeoutMs: z.number().int().positive().default(300000)
});

export type Config = z.infer<typeof ConfigSchema>;

function resolveDefaultPythonPath(): string {
  // 1) Explicit env always wins.
  if (process.env.PYTHON_PATH && process.env.PYTHON_PATH.trim()) {
    return process.env.PYTHON_PATH;
  }

  // 2) Prefer the project venv, even if the server is launched from another CWD.
  // dist/config.js → projectRoot/dist/config.js → projectRoot
  const thisFile = fileURLToPath(import.meta.url);
  const distDir = path.dirname(thisFile);
  const projectRoot = path.resolve(distDir, '..');

  const candidates = [
    path.join(projectRoot, 'python', '.venv', 'bin', 'python'),
    path.join(projectRoot, 'python', '.venv', 'bin', 'python3'),
    path.join(projectRoot, 'python', '.venv', 'Scripts', 'python.exe')
  ];

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  // 3) Final fallback to system python.
  return 'python3';
}

export function loadConfig(): Config {
  return ConfigSchema.parse({
    transport: process.env.MCP_TRANSPORT,
    httpPort: process.env.MCP_HTTP_PORT ? parseInt(process.env.MCP_HTTP_PORT, 10) : undefined,
    pythonPath: resolveDefaultPythonPath(),
    maxSessionMemoryMB: process.env.MAX_SESSION_MEMORY_MB
      ? parseInt(process.env.MAX_SESSION_MEMORY_MB, 10)
      : undefined,
    plotOutputDir: process.env.PLOT_OUTPUT_DIR,
    logLevel: process.env.LOG_LEVEL,
    pythonPoolSize: process.env.PYTHON_POOL_SIZE ? parseInt(process.env.PYTHON_POOL_SIZE, 10) : undefined,
    executionTimeoutMs: process.env.EXECUTION_TIMEOUT_MS
      ? parseInt(process.env.EXECUTION_TIMEOUT_MS, 10)
      : undefined
  });
}

