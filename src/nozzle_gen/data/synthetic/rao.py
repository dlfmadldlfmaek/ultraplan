"""Rao bell (TOP / 80% bell) approximation generator."""
from __future__ import annotations

import numpy as np

from .common import assemble_contour, make_param_vector

TYPE_IDX = 1

# Rough Rao TOP approximation tables (eps -> theta_n, theta_e in degrees)
# Source: simplified interpolation of standard 80% bell charts.
_EPS_TABLE = np.array([5.0, 10.0, 20.0, 30.0, 40.0, 60.0, 100.0])
_THETA_N = np.array([26.0, 30.0, 33.0, 35.0, 36.0, 37.0, 38.0])
_THETA_E = np.array([13.0, 11.0, 9.5, 8.5, 8.0, 7.0, 6.0])


def _rao_angles(eps: float) -> tuple[float, float]:
    theta_n = float(np.interp(eps, _EPS_TABLE, _THETA_N))
    theta_e = float(np.interp(eps, _EPS_TABLE, _THETA_E))
    return theta_n, theta_e


def _bell_profile(throat_r: float, exit_r: float, theta_n_deg: float,
                  theta_e_deg: float, n: int = 64) -> np.ndarray:
    """Parabolic bell from throat (slope tan(theta_n)) to exit (slope tan(theta_e))."""
    s = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Parabola in (s, r): r(s) = a s^2 + b s + c
    # r(0)=throat_r, r(1)=exit_r
    # dr/ds at s=0 ∝ tan(theta_n), at s=1 ∝ tan(theta_e), but absolute scale set by length.
    # We use relative slope ratio to choose a, b given r(0), r(1).
    # Let dr/ds(0) = k * tan(theta_n), dr/ds(1) = k * tan(theta_e). With parabola
    # b = k tan(theta_n), 2a + b = k tan(theta_e) → a = k(tan_e - tan_n)/2
    # r(1) - r(0) = a + b = k(tan_e + tan_n)/2 → k = 2(exit_r-throat_r)/(tan_n+tan_e)
    tan_n = np.tan(np.deg2rad(theta_n_deg))
    tan_e = np.tan(np.deg2rad(theta_e_deg))
    k = 2.0 * (exit_r - throat_r) / (tan_n + tan_e + 1e-9)
    b = k * tan_n
    a = 0.5 * k * (tan_e - tan_n)
    c = throat_r
    r = a * s * s + b * s + c
    return r.astype(np.float32)


def sample(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    throat_r = float(rng.uniform(0.02, 0.5))
    eps = float(rng.uniform(4.0, 80.0))
    exit_r = throat_r * np.sqrt(eps)
    chamber_r = throat_r * float(rng.uniform(2.0, 4.0))
    conv_half_angle = float(rng.uniform(25.0, 45.0))

    theta_n, theta_e = _rao_angles(eps)
    # Add small jitter
    theta_n = float(np.clip(theta_n + rng.normal(0.0, 1.0), 15.0, 45.0))
    theta_e = float(np.clip(theta_e + rng.normal(0.0, 0.5), 3.0, 15.0))

    # 80% bell length: 0.8 * conical_length(15deg)
    conical_div_len = (exit_r - throat_r) / np.tan(np.deg2rad(15.0))
    div_len = 0.8 * conical_div_len
    conv_len = (chamber_r - throat_r) / np.tan(np.deg2rad(conv_half_angle))
    chamber_len = float(rng.uniform(0.5, 2.0)) * chamber_r
    nozzle_len = chamber_len + conv_len + div_len

    chamber_frac = chamber_len / nozzle_len
    conv_frac = conv_len / nozzle_len

    div_profile = _bell_profile(throat_r, exit_r, theta_n, theta_e, n=64)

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
