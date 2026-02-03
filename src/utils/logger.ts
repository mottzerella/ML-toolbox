import winston from 'winston';
import type { Config } from '../config.js';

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
        // STDIO MCP requires stdout to remain protocol-only JSON.
        // Route all logs to stderr and keep them uncolored to avoid ANSI bytes.
        stderrLevels: ['error', 'warn', 'info', 'debug']
      })
    ]
  });
}

export type Logger = ReturnType<typeof createLogger>;

