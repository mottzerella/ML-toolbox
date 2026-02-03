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

