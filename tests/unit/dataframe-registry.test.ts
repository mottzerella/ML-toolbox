import { describe, expect, it } from 'vitest';
import { DataFrameRegistry } from '../../src/session/dataframe-registry.js';
import { ErrorCode, MCPToolError } from '../../src/utils/errors.js';

function makeLogger() {
  return {
    info: () => undefined,
    debug: () => undefined,
    error: () => undefined
  } as any;
}

describe('DataFrameRegistry', () => {
  it('enforces maxSessionMemoryMB and throws MCPToolError(MEMORY_LIMIT)', () => {
    const config = { maxSessionMemoryMB: 1 } as any; // 1MB
    const registry = new DataFrameRegistry(config, makeLogger());

    registry.registerDataFrame({
      name: 'a',
      shape: [1, 1],
      columns: ['x'],
      dtypes: { x: 'float64' },
      memoryBytes: 800 * 1024,
      createdAt: new Date(),
      lastAccessedAt: new Date()
    });

    expect(() => {
      registry.registerDataFrame({
        name: 'b',
        shape: [1, 1],
        columns: ['x'],
        dtypes: { x: 'float64' },
        memoryBytes: 400 * 1024,
        createdAt: new Date(),
        lastAccessedAt: new Date()
      });
    }).toThrowError(MCPToolError);

    try {
      registry.registerDataFrame({
        name: 'b',
        shape: [1, 1],
        columns: ['x'],
        dtypes: { x: 'float64' },
        memoryBytes: 400 * 1024,
        createdAt: new Date(),
        lastAccessedAt: new Date()
      });
    } catch (e) {
      expect((e as MCPToolError).code).toBe(ErrorCode.MEMORY_LIMIT);
    }
  });

  it('does not double-count memory when overwriting an existing DataFrame name', () => {
    const config = { maxSessionMemoryMB: 1 } as any; // 1MB
    const registry = new DataFrameRegistry(config, makeLogger());

    registry.registerDataFrame({
      name: 'a',
      shape: [1, 1],
      columns: ['x'],
      dtypes: { x: 'float64' },
      memoryBytes: 800 * 1024,
      createdAt: new Date(),
      lastAccessedAt: new Date()
    });

    // Overwrite with smaller memory; should not exceed limit
    registry.registerDataFrame({
      name: 'a',
      shape: [1, 1],
      columns: ['x'],
      dtypes: { x: 'float64' },
      memoryBytes: 600 * 1024,
      createdAt: new Date(),
      lastAccessedAt: new Date()
    });

    const meta = registry.getDataFrame('a');
    expect(meta.memoryBytes).toBe(600 * 1024);
  });
});

