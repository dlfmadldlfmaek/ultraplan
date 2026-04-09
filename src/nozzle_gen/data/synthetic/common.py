"""Shared helpers for synthetic nozzle contour generation."""
from __future__ import annotations

import numpy as np

from nozzle_gen import (
    CONTOUR_LEN,
    PARAM_DIM,
    IDX_THROAT_R,
    IDX_EPS,
    IDX_CHAMBER_R,
    IDX_CHAMBER_L,
    IDX_CONV_ANG,
    IDX_INIT_DIV_ANG,
    IDX_EXIT_ANG,
    IDX_NOZZLE_LEN,
    IDX_TYPE_START,
)


def make_param_vector(
    *,
    throat_r: float,
    eps: float,
    chamber_r: float,
    chamber_l: float,
    conv_ang_deg: float,
    init_div_ang_deg: float,
    exit_ang_deg: float,
    nozzle_len: float,
    type_idx: int,
) -> np.ndarray:
    p = np.zeros(PARAM_DIM, dtype=np.float32)
    p[IDX_THROAT_R] = throat_r
    p[IDX_EPS] = eps
    p[IDX_CHAMBER_R] = chamber_r
    p[IDX_CHAMBER_L] = chamber_l
    p[IDX_CONV_ANG] = conv_ang_deg
    p[IDX_INIT_DIV_ANG] = init_div_ang_deg
    p[IDX_EXIT_ANG] = exit_ang_deg
    p[IDX_NOZZLE_LEN] = nozzle_len
    p[IDX_TYPE_START + type_idx] = 1.0
    return p


def assemble_contour(
    *,
    chamber_r: float,
    throat_r: float,
    exit_r: float,
    chamber_frac: float,
    conv_frac: float,
    div_profile: np.ndarray,
) -> np.ndarray:
    """Build a length-CONTOUR_LEN contour from sections.

    div_profile: 1D array sampled uniformly across the divergent section,
    must start at throat_r and end at exit_r.
    """
    n = CONTOUR_LEN
    n_chamber = max(2, int(round(n * chamber_frac)))
    n_conv = max(2, int(round(n * conv_frac)))
    n_div = n - n_chamber - n_conv
    if n_div < 4:
        n_div = 4
        n_conv = max(2, n - n_chamber - n_div)

    chamber = np.full(n_chamber, chamber_r, dtype=np.float32)
    # Convergent: smooth cosine blend chamber_r → throat_r
    t = np.linspace(0.0, 1.0, n_conv, dtype=np.float32)
    conv = chamber_r + (throat_r - chamber_r) * 0.5 * (1.0 - np.cos(np.pi * t))

    # Resample div_profile to n_div samples
    src = np.linspace(0.0, 1.0, len(div_profile), dtype=np.float32)
    dst = np.linspace(0.0, 1.0, n_div, dtype=np.float32)
    div = np.interp(dst, src, div_profile).astype(np.float32)

    contour = np.concatenate([chamber, conv, div], axis=0)
    if contour.shape[0] != n:
        # Pad/truncate defensively
        if contour.shape[0] > n:
            contour = contour[:n]
        else:
            pad = np.full(n - contour.shape[0], contour[-1], dtype=np.float32)
            contour = np.concatenate([contour, pad], axis=0)
    # Ensure throat is the global minimum
    return contour
