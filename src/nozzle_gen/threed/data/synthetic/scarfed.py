"""Scarfed nozzle: divergent section length varies sinusoidally with theta.

Models a tilted exit plane (Pegasus, X-15) by stretching the divergent
section on one side and compressing it on the other, while keeping the
chamber and throat axisymmetric.
"""
from __future__ import annotations

import numpy as np

from .common import (
    base_axisymmetric_profile,
    make_param_vector_3d,
    theta_grid,
    x_grid,
)

TYPE_IDX = 1


def sample(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    contour, info = base_axisymmetric_profile(rng)
    base = info["base"]
    n_theta, n_x = contour.shape
    theta = theta_grid()
    xs = x_grid()

    # Throat index in the base profile
    throat_idx = int(np.argmin(base))
    if throat_idx >= n_x - 4:
        # Degenerate base; return axisymmetric
        params = make_param_vector_3d(
            throat_r=info["throat_r"],
            eps=info["eps"],
            chamber_r=info["chamber_r"],
            chamber_l=info["chamber_len"],
            conv_ang_deg=info["conv_half_angle"],
            init_div_ang_deg=info["theta_n"],
            exit_ang_deg=info["theta_e"],
            nozzle_len=info["nozzle_len"],
            type_idx=TYPE_IDX,
        )
        return params, contour

    scarf_deg = float(rng.uniform(5.0, 25.0))
    scarf_rad = np.deg2rad(scarf_deg)

    # For each theta, scale the divergent x-axis by (1 + alpha * cos(theta))
    # alpha is chosen so the maximum geometric stretch matches tan(scarf_rad).
    alpha = float(np.clip(np.tan(scarf_rad) * 0.5, 0.0, 0.45))

    div_xs = np.linspace(0.0, 1.0, n_x - throat_idx, dtype=np.float32)
    div_base = base[throat_idx:].astype(np.float32)
    new_contour = contour.copy()
    for ti, t in enumerate(theta):
        stretch = 1.0 + alpha * float(np.cos(t))
        # Sample div_base along a stretched parameter
        sampled_x = np.clip(div_xs / stretch, 0.0, 1.0)
        new_div = np.interp(sampled_x, div_xs, div_base).astype(np.float32)
        new_contour[ti, throat_idx:] = new_div

    params = make_param_vector_3d(
        throat_r=info["throat_r"],
        eps=info["eps"],
        chamber_r=info["chamber_r"],
        chamber_l=info["chamber_len"],
        conv_ang_deg=info["conv_half_angle"],
        init_div_ang_deg=info["theta_n"],
        exit_ang_deg=info["theta_e"],
        nozzle_len=info["nozzle_len"],
        type_idx=TYPE_IDX,
        scarf_angle_deg=scarf_deg,
        lobe_count=0,
        lobe_amp_max=0.0,
    )
    return params, new_contour
