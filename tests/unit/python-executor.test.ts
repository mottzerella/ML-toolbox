import { describe, expect, it, vi } from 'vitest';

vi.mock('fs', () => {
  return {
    default: {
      existsSync: () => true
    }
  };
});

let lastInstance: any = null;
vi.mock('python-shell', async () => {
  class FakePythonShell {
    handlers: Record<string, ((...args: any[]) => void)[]> = {};
    ended = false;
    lastSent: any = null;

    constructor() {
      lastInstance = this;
    }

    on(event: string, cb: (...args: any[]) => void) {
      this.handlers[event] = this.handlers[event] || [];
      this.handlers[event].push(cb);
      return this;
    }

    send(message: any) {
      this.lastSent = message;
      return this;
    }

    end(cb?: (...args: any[]) => void) {
      this.ended = true;
      cb?.();
      return this;
    }

    emit(event: string, ...args: any[]) {
      for (const cb of this.handlers[event] || []) cb(...args);
    }
  }

  return {
    PythonShell: FakePythonShell
  };
});

import { PythonExecutor } from '../../src/bridge/python-executor.js';
import { ErrorCode, MCPToolError } from '../../src/utils/errors.js';

function makeLogger() {
  return {
    debug: () => undefined,
    info: () => undefined,
    error: () => undefined
  } as any;
}

describe('PythonExecutor', () => {
  it('maps python success:false into MCPToolError(PYTHON_ERROR)', async () => {
    const exec = new PythonExecutor({ pythonPath: 'python3', executionTimeoutMs: 1000 } as any, makeLogger());

    const p = exec.execute('x', 'y', {});
    const id = lastInstance?.lastSent?.id;
    lastInstance.emit('message', {
      id,
      success: false,
      error: { type: 'ValueError', message: 'bad', traceback: 'trace' }
    });
    await expect(p).rejects.toMatchObject({ code: ErrorCode.PYTHON_ERROR });
  });

  it('times out and returns MCPToolError(TIMEOUT) when Python does not respond', async () => {
    vi.useFakeTimers();

    const exec = new PythonExecutor({ pythonPath: 'python3', executionTimeoutMs: 10 } as any, makeLogger());
    const promise = exec.execute('x', 'y', {});
    // Prevent PromiseRejectionHandledWarning by attaching a handler immediately.
    void promise.catch(() => undefined);

    await vi.advanceTimersByTimeAsync(11);
    await expect(promise).rejects.toBeInstanceOf(MCPToolError);
    await expect(promise).rejects.toMatchObject({ code: ErrorCode.TIMEOUT });

    vi.useRealTimers();
  });
});

