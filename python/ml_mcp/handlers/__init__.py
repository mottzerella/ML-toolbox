"""
Handler modules callable by the Node.js MCP server.

Each handler exposes a fixed set of functions. The Python executor routes calls by:
- handler name (module)
- method name (function)
"""

from . import (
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

__all__ = [
    "data_prep",
    "eda",
    "statistics",
    "timeseries",
    "session",
    "performance",
    "distribution",
    "volatility",
    "memory",
    "regime",
    "changepoint",
    "causality",
    "nonlinear",
    "factor",
    "cv",
    "deep_learning",
]

