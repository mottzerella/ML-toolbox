"""
In-memory DataFrame registry for the Python side.
Maintains DataFrames between calls within a session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import threading

import pandas as pd


@dataclass(frozen=True)
class DataFrameInfo:
    shape: List[int]
    columns: List[str]
    dtypes: Dict[str, str]
    memory_bytes: int


class DataFrameRegistry:
    """Thread-safe DataFrame registry."""

    def __init__(self) -> None:
        self._dataframes: Dict[str, pd.DataFrame] = {}
        self._lock = threading.RLock()

    def set(self, name: str, df: pd.DataFrame) -> None:
        with self._lock:
            self._dataframes[name] = df

    def get(self, name: str) -> pd.DataFrame:
        with self._lock:
            if name not in self._dataframes:
                raise KeyError(f"DataFrame '{name}' not found")
            return self._dataframes[name]

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._dataframes

    def drop(self, name: str) -> None:
        with self._lock:
            if name in self._dataframes:
                del self._dataframes[name]

    def list_names(self) -> List[str]:
        with self._lock:
            return list(self._dataframes.keys())

    def clear(self) -> None:
        with self._lock:
            self._dataframes.clear()

    def get_info(self, name: str) -> Dict[str, object]:
        df = self.get(name)
        return {
            "shape": [int(df.shape[0]), int(df.shape[1])],
            "columns": [str(c) for c in df.columns.tolist()],
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            "memory_bytes": int(df.memory_usage(deep=True).sum()),
        }


dataframe_registry = DataFrameRegistry()

