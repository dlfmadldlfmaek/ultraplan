"""Axisymmetric 3D nozzle (1D Rao bell broadcast over theta)."""
from __future__ import annotations

import numpy as np

from .common import base_axisymmetric_profile, make_param_vector_3d

TYPE_IDX = 0


def sample(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    contour, info = base_axisymmetric_profile(rng)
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
        lobe_count=0,
        lobe_amp_max=0.0,
    )
    return params, contour
