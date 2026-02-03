"""
Session management handlers.

These operate on the Python DataFrame registry (actual data storage).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..registry import DataFrameRegistry


def _resolve_and_validate_path(path_str: str, allowed_dirs: Optional[List[str]]) -> Path:
    p = Path(path_str).expanduser()
    if not p.is_absolute():
        raise ValueError("path must be an absolute path")

    resolved = p.resolve()
    if allowed_dirs:
        allowed_resolved = [Path(d).expanduser().resolve() for d in allowed_dirs]
        if not any(str(resolved).startswith(str(ad) + os.sep) or resolved == ad for ad in allowed_resolved):
            raise PermissionError(
                "path is outside allowed directories. Configure ALLOWED_DATA_DIRS on the Node side to permit this path."
            )

    return resolved


def list_dataframes(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    names = registry.list_names()
    frames: List[Dict[str, Any]] = []
    total_bytes = 0
    for name in names:
        info = registry.get_info(name)
        total_bytes += int(info["memory_bytes"])
        frames.append(
            {
                "name": str(name),
                "shape": info["shape"],
                "memory_mb": float(info["memory_bytes"]) / (1024 * 1024),
            }
        )

    return {"dataframes": frames, "total_memory_mb": float(total_bytes) / (1024 * 1024)}


def preview_data(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    rows = int(params.get("rows", 10))
    position = str(params.get("position", "head"))
    columns = params.get("columns")

    df = registry.get(name)
    total_rows = int(len(df))

    if rows <= 0:
        raise ValueError("rows must be > 0")
    max_rows = 50
    if rows > max_rows:
        rows = max_rows

    view = df
    if columns is not None:
        if not isinstance(columns, list) or len(columns) == 0:
            raise ValueError("columns must be a non-empty list when provided")
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        view = df[columns]

    if position == "head":
        out = view.head(rows)
    elif position == "tail":
        out = view.tail(rows)
    elif position == "sample":
        out = view.sample(n=min(rows, total_rows), random_state=42) if total_rows > 0 else view.head(0)
    else:
        raise ValueError("position must be one of: head, tail, sample")

    # Ensure missing numeric values serialize as JSON null (not NaN).
    out = out.astype(object).replace({np.nan: None})
    data = out.where(pd.notnull(out), None).to_dict(orient="records")
    return {"name": name, "position": position, "rows_returned": int(len(out)), "total_rows": total_rows, "data": data}


def drop_dataframe(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    info = registry.get_info(name)
    freed_bytes = int(info["memory_bytes"])
    registry.drop(name)
    return {"dropped": name, "memory_freed_mb": float(freed_bytes) / (1024 * 1024)}


def export_data(params: Dict[str, Any], registry: DataFrameRegistry) -> Dict[str, Any]:
    name = str(params["name"])
    path_str = str(params["path"])
    fmt = str(params.get("format", "csv"))
    columns = params.get("columns")
    allowed_dirs = params.get("allowed_dirs")

    df = registry.get(name)
    out_path = _resolve_and_validate_path(path_str, allowed_dirs)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_df = df
    if columns is not None:
        if not isinstance(columns, list) or len(columns) == 0:
            raise ValueError("columns must be a non-empty list when provided")
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        export_df = df[columns]

    if fmt == "csv":
        export_df.to_csv(out_path, index=True)
    elif fmt == "excel":
        export_df.to_excel(out_path, index=True)
    elif fmt == "parquet":
        export_df.to_parquet(out_path, index=True)
    elif fmt == "json":
        export_df.to_json(out_path, orient="records")
    else:
        raise ValueError(f"Unsupported export format: {fmt}")

    file_size_mb = float(out_path.stat().st_size) / (1024 * 1024)
    return {
        "exported_to": str(out_path),
        "format": fmt,
        "rows": int(export_df.shape[0]),
        "columns": int(export_df.shape[1]),
        "file_size_mb": round(file_size_mb, 4),
    }

