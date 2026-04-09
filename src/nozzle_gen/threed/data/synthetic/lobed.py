"""Lobed (corrugated) nozzle: divergent radius modulated by k cosines around theta.

The lobe amplitude grows from zero at the throat to lobe_amp_max at the exit
so the throat remains axisymmetric (preserves choked flow integrity).
"""
from __future__ import annotations

import numpy as np

from .common import (
    base_axisymmetric_profile,
    make_param_vector_3d,
    theta_grid,
)

TYPE_IDX = 2


def sample(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    contour, info = base_axisymmetric_profile(rng)
    base = info["base"]
    n_theta, n_x = contour.shape
    theta = theta_grid()

    throat_idx = int(np.argmin(base))
    if throat_idx >= n_x - 4:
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

    lobe_count = int(rng.choice([3, 4, 5, 6, 8]))
    lobe_amp_max = float(rng.uniform(0.04, 0.12))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # Amplitude ramp 0 → lobe_amp_max along the divergent section
    div_len = n_x - throat_idx
    amp_along_x = np.zeros(n_x, dtype=np.float32)
    amp_along_x[throat_idx:] = lobe_amp_max * np.linspace(0.0, 1.0, div_len, dtype=np.float32)

    cos_term = np.cos(lobe_count * theta + phase).astype(np.float32)  # (NTHETA,)
    perturbation = cos_term[:, None] * amp_along_x[None, :]            # (NTHETA, NX)
    new_contour = contour * (1.0 + perturbation)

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
        scarf_angle_deg=0.0,
        lobe_count=lobe_count,
        lobe_amp_max=lobe_amp_max,
    )
    return params, new_contour
