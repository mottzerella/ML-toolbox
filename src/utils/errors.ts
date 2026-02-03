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
  UNKNOWN_ERROR = 'UNKNOWN_ERROR'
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
        suggestion: this.suggestion
      }
    };
  }
}

