"""Conical nozzle parametric generator."""
from __future__ import annotations

import numpy as np

from .common import assemble_contour, make_param_vector

TYPE_IDX = 0


def sample(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    throat_r = float(rng.uniform(0.02, 0.5))
    eps = float(rng.uniform(4.0, 80.0))
    exit_r = throat_r * np.sqrt(eps)
    chamber_r = throat_r * float(rng.uniform(2.0, 4.0))
    half_angle = float(rng.uniform(12.0, 18.0))  # degrees
    conv_half_angle = float(rng.uniform(25.0, 45.0))

    div_len = (exit_r - throat_r) / np.tan(np.deg2rad(half_angle))
    conv_len = (chamber_r - throat_r) / np.tan(np.deg2rad(conv_half_angle))
    chamber_len = float(rng.uniform(0.5, 2.0)) * chamber_r
    nozzle_len = chamber_len + conv_len + div_len

    chamber_frac = chamber_len / nozzle_len
    conv_frac = conv_len / nozzle_len

    # Linear cone profile
    div_profile = np.linspace(throat_r, exit_r, 64, dtype=np.float32)

    contour = assemble_contour(
        chamber_r=chamber_r,
        throat_r=throat_r,
        exit_r=exit_r,
        chamber_frac=chamber_frac,
        conv_frac=conv_frac,
        div_profile=div_profile,
    )
    params = make_param_vector(
        throat_r=throat_r,
        eps=eps,
        chamber_r=chamber_r,
        chamber_l=chamber_len,
        conv_ang_deg=conv_half_angle,
        init_div_ang_deg=half_angle,
        exit_ang_deg=half_angle,
        nozzle_len=nozzle_len,
        type_idx=TYPE_IDX,
    )
    return params, contour
