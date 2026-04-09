"""3D nozzle visualization: surface render + cross sections."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nozzle_gen.threed import (
    IDX_EPS,
    IDX_LOBE_AMP,
    IDX_LOBE_K,
    IDX_NOZZLE_LEN,
    IDX_SCARF,
    IDX_THROAT_R,
    IDX_TYPE_START,
    NTHETA,
    NX,
)


def _full_theta_grid(contour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Close the surface by repeating the first theta column."""
    theta = np.linspace(0.0, 2.0 * np.pi, NTHETA + 1)
    closed = np.concatenate([contour, contour[:1, :]], axis=0)
    return theta, closed


def plot_nozzle_3d(
    contour: np.ndarray,
    params: np.ndarray | None,
    out_path: str | Path,
    title: str | None = None,
) -> None:
    """Render the nozzle as a 3D surface in (x, y, z)."""
    if params is not None and params[IDX_NOZZLE_LEN] > 0:
        L = float(params[IDX_NOZZLE_LEN])
    else:
        L = 1.0
    x = np.linspace(0.0, L, NX)
    theta, closed = _full_theta_grid(contour)

    X = np.broadcast_to(x[None, :], closed.shape)
    Y = closed * np.cos(theta[:, None])
    Z = closed * np.sin(theta[:, None])

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        X, Y, Z,
        rstride=1, cstride=4,
        cmap="viridis", edgecolor="none", alpha=0.85,
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    if title:
        ax.set_title(title)
    if params is not None:
        type_idx = int(np.argmax(params[IDX_TYPE_START : IDX_TYPE_START + 3]))
        type_name = ["axisym", "scarfed", "lobed"][type_idx]
        info = (
            f"{type_name} | rt={params[IDX_THROAT_R]:.3f}m | ε={params[IDX_EPS]:.1f} | "
            f"L={L:.2f}m | scarf={params[IDX_SCARF]:.1f}° | lobes={int(params[IDX_LOBE_K])}"
        )
        fig.text(0.02, 0.95, info, fontsize=8,
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    # Equal aspect approximation
    max_r = float(closed.max())
    ax.set_box_aspect([L / max(1e-3, 2 * max_r), 1, 1])

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_cross_sections(
    contour: np.ndarray,
    out_path: str | Path,
    n_sections: int = 4,
) -> None:
    """Plot a few axial cross-sections (closed (y, z) curves)."""
    indices = np.linspace(NX // 8, NX - 1, n_sections, dtype=int)
    theta, closed = _full_theta_grid(contour)
    fig, axes = plt.subplots(1, n_sections, figsize=(3 * n_sections, 3))
    if n_sections == 1:
        axes = [axes]
    for ax, idx in zip(axes, indices):
        r_slice = closed[:, idx]
        y = r_slice * np.cos(theta)
        z = r_slice * np.sin(theta)
        ax.plot(y, z, color="C0")
        ax.fill(y, z, alpha=0.15)
        ax.set_aspect("equal")
        ax.set_title(f"x[{idx}]")
        ax.set_xticks([])
        ax.set_yticks([])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
