"""Shared helpers for 3D nozzle generators."""
from __future__ import annotations

import numpy as np

from nozzle_gen.data.synthetic.common import assemble_contour as _assemble_1d
from nozzle_gen.data.synthetic.rao import _bell_profile, _rao_angles
from nozzle_gen.threed import (
    IDX_CHAMBER_L,
    IDX_CHAMBER_R,
    IDX_CONV_ANG,
    IDX_EPS,
    IDX_EXIT_ANG,
    IDX_INIT_DIV_ANG,
    IDX_LOBE_AMP,
    IDX_LOBE_K,
    IDX_NOZZLE_LEN,
    IDX_SCARF,
    IDX_THROAT_R,
    IDX_TYPE_START,
    NTHETA,
    NX,
    PARAM_DIM_3D,
)


def make_param_vector_3d(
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
    scarf_angle_deg: float = 0.0,
    lobe_count: int = 0,
    lobe_amp_max: float = 0.0,
) -> np.ndarray:
    p = np.zeros(PARAM_DIM_3D, dtype=np.float32)
    p[IDX_THROAT_R] = throat_r
    p[IDX_EPS] = eps
    p[IDX_CHAMBER_R] = chamber_r
    p[IDX_CHAMBER_L] = chamber_l
    p[IDX_CONV_ANG] = conv_ang_deg
    p[IDX_INIT_DIV_ANG] = init_div_ang_deg
    p[IDX_EXIT_ANG] = exit_ang_deg
    p[IDX_NOZZLE_LEN] = nozzle_len
    p[IDX_TYPE_START + type_idx] = 1.0
    p[IDX_SCARF] = scarf_angle_deg
    p[IDX_LOBE_K] = float(lobe_count)
    p[IDX_LOBE_AMP] = lobe_amp_max
    return p


def base_axisymmetric_profile(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Sample a 1D axisymmetric base contour and return it broadcast to (NTHETA, NX)."""
    throat_r = float(rng.uniform(0.05, 0.5))
    eps = float(rng.uniform(8.0, 80.0))
    exit_r = throat_r * np.sqrt(eps)
    chamber_r = throat_r * float(rng.uniform(2.0, 4.0))
    conv_half_angle = float(rng.uniform(25.0, 45.0))

    theta_n, theta_e = _rao_angles(eps)
    theta_n = float(np.clip(theta_n + rng.normal(0.0, 1.0), 18.0, 42.0))
    theta_e = float(np.clip(theta_e + rng.normal(0.0, 0.5), 4.0, 14.0))

    conical_div_len = (exit_r - throat_r) / np.tan(np.deg2rad(15.0))
    div_len = 0.85 * conical_div_len
    conv_len = (chamber_r - throat_r) / np.tan(np.deg2rad(conv_half_angle))
    chamber_len = float(rng.uniform(0.5, 2.0)) * chamber_r
    nozzle_len = chamber_len + conv_len + div_len

    chamber_frac = chamber_len / nozzle_len
    conv_frac = conv_len / nozzle_len

    div_profile = _bell_profile(throat_r, exit_r, theta_n, theta_e, n=64)

    base = _assemble_1d(
        chamber_r=chamber_r,
        throat_r=throat_r,
        exit_r=exit_r,
        chamber_frac=chamber_frac,
        conv_frac=conv_frac,
        div_profile=div_profile,
    )
    if base.shape[0] != NX:
        # Resample to NX (NX matches the 1D CONTOUR_LEN by default).
        src = np.linspace(0.0, 1.0, base.shape[0], dtype=np.float32)
        dst = np.linspace(0.0, 1.0, NX, dtype=np.float32)
        base = np.interp(dst, src, base).astype(np.float32)

    contour = np.broadcast_to(base, (NTHETA, NX)).astype(np.float32).copy()
    info = dict(
        throat_r=throat_r,
        eps=eps,
        chamber_r=chamber_r,
        chamber_len=chamber_len,
        conv_half_angle=conv_half_angle,
        theta_n=theta_n,
        theta_e=theta_e,
        nozzle_len=nozzle_len,
        base=base,
    )
    return contour, info


def theta_grid() -> np.ndarray:
    return np.linspace(0.0, 2.0 * np.pi, NTHETA, endpoint=False, dtype=np.float32)


def x_grid() -> np.ndarray:
    return np.linspace(0.0, 1.0, NX, dtype=np.float32)
