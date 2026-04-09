"""Truncated Ideal Contour (TIC) approximation generator.

We avoid full Method of Characteristics; instead we perturb the Rao bell
toward an ideal-like shape (slightly fuller bell, lower exit angle).
"""
from __future__ import annotations

import numpy as np

from .common import assemble_contour, make_param_vector
from .rao import _bell_profile, _rao_angles

TYPE_IDX = 2


def sample(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    throat_r = float(rng.uniform(0.02, 0.5))
    eps = float(rng.uniform(6.0, 100.0))
    exit_r = throat_r * np.sqrt(eps)
    chamber_r = throat_r * float(rng.uniform(2.0, 4.0))
    conv_half_angle = float(rng.uniform(25.0, 45.0))

    theta_n, theta_e = _rao_angles(eps)
    # TIC: slightly larger initial divergence and smaller exit angle than Rao 80%
    theta_n = float(np.clip(theta_n + rng.uniform(2.0, 5.0), 18.0, 50.0))
    theta_e = float(np.clip(theta_e - rng.uniform(0.5, 2.0), 2.0, 12.0))

    # TIC tends to be longer than 80% bell (close to 90-100% of conical length)
    conical_div_len = (exit_r - throat_r) / np.tan(np.deg2rad(15.0))
    div_len = float(rng.uniform(0.9, 1.05)) * conical_div_len
    conv_len = (chamber_r - throat_r) / np.tan(np.deg2rad(conv_half_angle))
    chamber_len = float(rng.uniform(0.5, 2.0)) * chamber_r
    nozzle_len = chamber_len + conv_len + div_len

    chamber_frac = chamber_len / nozzle_len
    conv_frac = conv_len / nozzle_len

    div_profile = _bell_profile(throat_r, exit_r, theta_n, theta_e, n=64)
    # Mild distortion: blend with a power-law to bias toward fuller bell
    s = np.linspace(0.0, 1.0, len(div_profile), dtype=np.float32)
    bias = throat_r + (exit_r - throat_r) * np.power(s, 0.7)
    alpha = float(rng.uniform(0.2, 0.5))
    div_profile = (1.0 - alpha) * div_profile + alpha * bias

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
        init_div_ang_deg=theta_n,
        exit_ang_deg=theta_e,
        nozzle_len=nozzle_len,
        type_idx=TYPE_IDX,
    )
    return params, contour
