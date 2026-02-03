import { v4 as uuidv4 } from 'uuid';
import type { Config } from '../config.js';
import type { Logger } from '../utils/logger.js';
import { MCPToolError, ErrorCode } from '../utils/errors.js';
import type { DataFrameMetadata, Session } from './types.js';

export class DataFrameRegistry {
  private readonly sessions: Map<string, Session> = new Map();
  private currentSessionId: string;

  constructor(
    private readonly config: Config,
    private readonly logger: Logger
  ) {
    this.currentSessionId = this.createSession();
  }

  createSession(): string {
    const sessionId = uuidv4();
    const now = new Date();

    this.sessions.set(sessionId, {
      id: sessionId,
      dataframes: new Map(),
      totalMemoryBytes: 0,
      createdAt: now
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

    const maxBytes = this.config.maxSessionMemoryMB * 1024 * 1024;
    const existing = session.dataframes.get(metadata.name);
    const existingBytes = existing ? existing.memoryBytes : 0;

    // If overwriting, compute delta so we can check the true resulting total.
    const newTotal = session.totalMemoryBytes - existingBytes + metadata.memoryBytes;

    if (newTotal > maxBytes) {
      throw new MCPToolError(
        ErrorCode.MEMORY_LIMIT,
        `Adding DataFrame '${metadata.name}' would exceed session memory limit`,
        `Current usage: ${(session.totalMemoryBytes / 1024 / 1024).toFixed(2)}MB. ` +
          `Limit: ${this.config.maxSessionMemoryMB}MB. ` +
          `Use drop_dataframe to free memory.`
      );
    }

    if (existing) {
      session.dataframes.delete(metadata.name);
      session.totalMemoryBytes -= existing.memoryBytes;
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

