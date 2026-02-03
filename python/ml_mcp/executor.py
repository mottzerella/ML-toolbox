#!/usr/bin/env python3
"""
Main execution entry point for the ML MCP Python bridge.
Receives JSON commands from Node.js and routes to appropriate handlers.

This module does not execute arbitrary code. It routes to a fixed handler map.

Important: This file must run correctly when executed as:
- a module (python -m ml_mcp.executor)
- a script (python ml_mcp/executor.py) as used by Node.js python-shell
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Dict


def _ensure_importable_package() -> None:
    """
    Ensure `import ml_mcp...` works even when this file is executed as a script.
    """
    if __package__:
        return

    # executor.py lives in python/ml_mcp/executor.py
    package_dir = Path(__file__).resolve().parent
    python_dir = package_dir.parent
    sys.path.insert(0, str(python_dir))


_ensure_importable_package()

from ml_mcp.handlers import (  # noqa: E402
    data_prep,
    eda,
    statistics,
    timeseries,
    session,
    performance,
    distribution,
    volatility,
    memory,
    regime,
    changepoint,
    causality,
    nonlinear,
    factor,
    cv,
    deep_learning,
)
from ml_mcp.registry import dataframe_registry  # noqa: E402

HANDLERS = {
    "data_prep": data_prep,
    "eda": eda,
    "statistics": statistics,
    "timeseries": timeseries,
    "session": session,
    "performance": performance,
    "distribution": distribution,
    "volatility": volatility,
    "memory": memory,
    "regime": regime,
    "changepoint": changepoint,
    "causality": causality,
    "nonlinear": nonlinear,
    "factor": factor,
    "cv": cv,
    "deep_learning": deep_learning,
}

def _sanitize_for_json(value: Any) -> Any:
    # Convert non-JSON floats into None (so JSON has null).
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value

    # Common scalar types from numpy/pandas expose `.item()`.
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _sanitize_for_json(item())
        except Exception:
            pass

    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]

    return value


def _safe_json_dumps(payload: Dict[str, Any]) -> str:
    """
    Always return a valid JSON string. If serialization fails, return a structured error object.
    """
    try:
        return json.dumps(payload, allow_nan=False)
    except Exception as e:
        request_id = payload.get("id")
        fallback: Dict[str, Any] = {
            "success": False,
            "error": {
                "type": "SerializationError",
                "message": str(e),
            },
        }
        if request_id is not None:
            fallback["id"] = request_id
        return json.dumps(fallback, allow_nan=False)


def execute(command: Dict[str, Any]) -> Dict[str, Any]:
    request_id = command.get("id")
    handler_name = command.get("handler")
    method_name = command.get("method")
    params = command.get("params", {}) or {}

    if handler_name not in HANDLERS:
        resp: Dict[str, Any] = {
            "success": False,
            "error": {
                "type": "UnknownHandler",
                "message": f"Unknown handler: {handler_name}",
            },
        }
        if request_id is not None:
            resp["id"] = request_id
        return resp

    handler = HANDLERS[handler_name]

    if not isinstance(method_name, str) or not hasattr(handler, method_name):
        resp = {
            "success": False,
            "error": {
                "type": "UnknownMethod",
                "message": f"Unknown method: {handler_name}.{method_name}",
            },
        }
        if request_id is not None:
            resp["id"] = request_id
        return resp

    try:
        method = getattr(handler, method_name)
        result = method(params, dataframe_registry)
        resp = {"success": True, "data": _sanitize_for_json(result)}
        if request_id is not None:
            resp["id"] = request_id
        return resp
    except Exception as e:
        resp = {
            "success": False,
            "error": {
                "type": type(e).__name__,
                "message": str(e),
                "traceback": traceback.format_exc(),
            },
        }
        if request_id is not None:
            resp["id"] = request_id
        return resp


def main() -> None:
    # Mode 1: one-shot execution (backwards compatible with previous Node bridge)
    if len(sys.argv) >= 2:
        try:
            command = json.loads(sys.argv[1])
        except json.JSONDecodeError as e:
            print(
                json.dumps(
                    {
                        "success": False,
                        "error": {
                            "type": "JSONDecodeError",
                            "message": str(e),
                        },
                    }
                ),
                flush=True,
            )
            return

        print(_safe_json_dumps(execute(command)), flush=True)
        return

    # Mode 2: long-lived process that reads JSON lines from stdin.
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            command = json.loads(raw)
        except json.JSONDecodeError as e:
            print(
                json.dumps(
                    {
                        "success": False,
                        "error": {"type": "JSONDecodeError", "message": str(e)},
                    }
                ),
                flush=True,
            )
            continue

        print(_safe_json_dumps(execute(command)), flush=True)


if __name__ == "__main__":
    main()

