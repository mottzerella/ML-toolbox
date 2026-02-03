from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Optional, Tuple
from uuid import uuid4


def get_plot_output_dir() -> Path:
    default_dir = os.environ.get("PLOT_OUTPUT_DIR", "/tmp/mcp_plots")
    out_dir = Path(default_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_figure(
    fig,
    output_path: Optional[str] = None,
    filename_prefix: str = "plot",
    dpi: int = 120,
) -> Tuple[str, str]:
    """
    Save matplotlib figure to disk and return (plot_path, plot_base64).
    """
    if output_path:
        p = Path(output_path).expanduser()
        if not p.is_absolute():
            raise ValueError("output_path must be an absolute path when provided")
        p.parent.mkdir(parents=True, exist_ok=True)
        plot_path = p
    else:
        out_dir = get_plot_output_dir()
        plot_path = out_dir / f"{filename_prefix}_{uuid4().hex}.png"

    fig.savefig(plot_path, dpi=dpi, bbox_inches="tight")

    data = plot_path.read_bytes()
    return str(plot_path), base64.b64encode(data).decode("utf-8")

