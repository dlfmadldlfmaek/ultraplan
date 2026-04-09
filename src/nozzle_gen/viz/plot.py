"""Plotting utilities for nozzle contours."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nozzle_gen import (
    IDX_EPS,
    IDX_NOZZLE_LEN,
    IDX_THROAT_R,
    IDX_TYPE_START,
)


def plot_nozzle(
    contour: np.ndarray,
    params: np.ndarray | None,
    out_path: str | Path,
    title: str | None = None,
) -> None:
    n = len(contour)
    if params is not None and params[IDX_NOZZLE_LEN] > 0:
        L = float(params[IDX_NOZZLE_LEN])
    else:
        L = 1.0
    x = np.linspace(0.0, L, n)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, contour, color="C0", lw=2, label="r(x)")
    ax.plot(x, -contour, color="C0", lw=2)
    ax.fill_between(x, contour, -contour, color="C0", alpha=0.1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("axial position (m)")
    ax.set_ylabel("radius (m)")
    ax.set_aspect("equal", adjustable="datalim")

    if title:
        ax.set_title(title)
    if params is not None:
        type_idx = int(np.argmax(params[IDX_TYPE_START : IDX_TYPE_START + 3]))
        type_name = ["conical", "rao", "tic"][type_idx]
        info = (
            f"type={type_name} | rt={params[IDX_THROAT_R]:.3f} m | "
            f"ε={params[IDX_EPS]:.1f} | L={L:.3f} m"
        )
        ax.text(
            0.02,
            0.95,
            info,
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_grid(
    contours: np.ndarray,
    params: np.ndarray | None,
    out_path: str | Path,
    cols: int = 4,
) -> None:
    n = len(contours)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2 * rows))
    axes = np.array(axes).reshape(rows, cols)
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        if i >= n:
            ax.axis("off")
            continue
        c = contours[i]
        x = np.linspace(0.0, 1.0, len(c))
        ax.plot(x, c, color="C0")
        ax.plot(x, -c, color="C0")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        if params is not None:
            ax.set_title(f"ε={params[i, IDX_EPS]:.1f}", fontsize=8)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
