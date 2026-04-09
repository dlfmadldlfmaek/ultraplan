"""3D nozzle animations: rotating camera + latent space walk."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from nozzle_gen.threed import (
    IDX_EPS,
    IDX_LOBE_K,
    IDX_NOZZLE_LEN,
    IDX_SCARF,
    IDX_THROAT_R,
    IDX_TYPE_START,
    NTHETA,
    NX,
)


def _build_surface(contour: np.ndarray, params: np.ndarray | None):
    """Return (X, Y, Z, L) ready for plot_surface, with theta closed."""
    if params is not None and params[IDX_NOZZLE_LEN] > 0:
        L = float(params[IDX_NOZZLE_LEN])
    else:
        L = 1.0
    x = np.linspace(0.0, L, NX)
    theta = np.linspace(0.0, 2.0 * np.pi, NTHETA + 1)
    closed = np.concatenate([contour, contour[:1, :]], axis=0)
    X = np.broadcast_to(x[None, :], closed.shape)
    Y = closed * np.cos(theta[:, None])
    Z = closed * np.sin(theta[:, None])
    return X, Y, Z, L


def _info_text(params: np.ndarray | None, L: float) -> str:
    if params is None:
        return ""
    type_idx = int(np.argmax(params[IDX_TYPE_START : IDX_TYPE_START + 3]))
    type_name = ["axisym", "scarfed", "lobed"][type_idx]
    return (
        f"{type_name} | rt={params[IDX_THROAT_R]:.3f}m | ε={params[IDX_EPS]:.1f} | "
        f"L={L:.2f}m | scarf={params[IDX_SCARF]:.1f}° | lobes={int(params[IDX_LOBE_K])}"
    )


def rotating_gif(
    contour: np.ndarray,
    params: np.ndarray | None,
    out_path: str | Path,
    *,
    frames: int = 60,
    fps: int = 20,
    elev: float = 20.0,
    title: str | None = None,
) -> Path:
    """Render a rotating-camera GIF (360° around the nozzle z axis)."""
    X, Y, Z, L = _build_surface(contour, params)
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(
        X, Y, Z, rstride=1, cstride=4, cmap="viridis",
        edgecolor="none", alpha=0.9,
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    if title:
        ax.set_title(title)
    info = _info_text(params, L)
    if info:
        fig.text(0.02, 0.96, info, fontsize=8,
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    max_r = float(np.abs(np.stack([Y, Z])).max())
    ax.set_box_aspect([L / max(1e-3, 2 * max_r), 1, 1])

    def update(i: int):
        ax.view_init(elev=elev, azim=(360.0 * i / frames))
        return (surf,)

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return Path(out_path)


def latent_walk_gif(
    decoder_fn,
    z_start: np.ndarray,
    z_end: np.ndarray,
    denormalize_contour_fn,
    denormalize_params_fn,
    out_path: str | Path,
    *,
    frames: int = 60,
    fps: int = 20,
    elev: float = 20.0,
    azim: float = 35.0,
    monotonize_fn=None,
) -> Path:
    """Animate decoding along a straight line in latent space.

    decoder_fn(z_batch) → (params_norm[B,P], contour_norm[B,1,NTHETA,NX])
    The denormalize functions convert to physical units.
    """
    ts = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    contours = []
    paramss = []
    import torch  # local import to keep module import-light
    for t in ts:
        z = (1.0 - float(t)) * z_start + float(t) * z_end
        z_t = torch.from_numpy(z[None, :]).to(torch.float32)
        with torch.no_grad():
            p_hat, c_hat = decoder_fn(z_t)
        p_np = denormalize_params_fn(p_hat.cpu().numpy())[0]
        c_np = denormalize_contour_fn(c_hat.squeeze(1).cpu().numpy())[0]
        if monotonize_fn is not None:
            c_np = monotonize_fn(c_np)
        contours.append(c_np)
        paramss.append(p_np)

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    X0, Y0, Z0, L0 = _build_surface(contours[0], paramss[0])
    surf_holder = {
        "obj": ax.plot_surface(
            X0, Y0, Z0, rstride=1, cstride=4, cmap="viridis",
            edgecolor="none", alpha=0.9,
        )
    }
    txt_holder = {"obj": fig.text(
        0.02, 0.96, _info_text(paramss[0], L0),
        fontsize=8, bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )}
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=elev, azim=azim)
    max_r = float(np.abs(np.stack([Y0, Z0])).max())
    ax.set_box_aspect([L0 / max(1e-3, 2 * max_r), 1, 1])

    def update(i: int):
        for c in list(ax.collections):
            c.remove()
        X, Y, Z, L = _build_surface(contours[i], paramss[i])
        surf_holder["obj"] = ax.plot_surface(
            X, Y, Z, rstride=1, cstride=4, cmap="viridis",
            edgecolor="none", alpha=0.9,
        )
        txt_holder["obj"].set_text(_info_text(paramss[i], L))
        return (surf_holder["obj"],)

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return Path(out_path)
