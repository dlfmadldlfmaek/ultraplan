"""Physics-based validation and parameter inference from contours."""
from __future__ import annotations

from dataclasses import dataclass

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


def throat_index(contour: np.ndarray) -> int:
    return int(np.argmin(contour))


def expansion_ratio(contour: np.ndarray) -> float:
    i = throat_index(contour)
    rt = float(contour[i])
    re = float(contour[-1])
    if rt <= 1e-9:
        return 0.0
    return (re / rt) ** 2


def _scale_tol(contour: np.ndarray, rel: float) -> float:
    span = float(contour.max() - contour.min())
    return max(rel * span, 1e-6)


def is_monotonic_post_throat(contour: np.ndarray, rel_tol: float = 0.02) -> bool:
    i = throat_index(contour)
    if i >= len(contour) - 2:
        return False
    div = contour[i:]
    tol = _scale_tol(contour, rel_tol)
    return bool(np.all(np.diff(div) >= -tol))


def is_monotonic_pre_throat(contour: np.ndarray, rel_tol: float = 0.02) -> bool:
    i = throat_index(contour)
    if i < 2:
        return False
    pre = contour[: i + 1]
    tol = _scale_tol(contour, rel_tol)
    return bool(np.all(np.diff(pre) <= tol))


@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str]


def validate(
    params: np.ndarray | None,
    contour: np.ndarray,
    *,
    tol_rel: float = 0.25,
) -> ValidationResult:
    reasons: list[str] = []
    if contour.ndim != 1 or contour.shape[0] != CONTOUR_LEN:
        reasons.append(f"contour shape {contour.shape} != ({CONTOUR_LEN},)")
        return ValidationResult(False, reasons)
    if not np.all(np.isfinite(contour)):
        reasons.append("contour has non-finite values")
    if np.any(contour <= 0):
        reasons.append("contour has non-positive radius")
    if not is_monotonic_pre_throat(contour):
        reasons.append("not monotonically decreasing before throat")
    if not is_monotonic_post_throat(contour):
        reasons.append("not monotonically increasing after throat")

    if params is not None:
        eps_c = expansion_ratio(contour)
        eps_p = float(params[IDX_EPS])
        if eps_p > 0 and abs(eps_c - eps_p) / eps_p > tol_rel:
            reasons.append(
                f"expansion ratio mismatch (contour={eps_c:.2f}, param={eps_p:.2f})"
            )
        rt_c = float(contour[throat_index(contour)])
        rt_p = float(params[IDX_THROAT_R])
        if rt_p > 0 and abs(rt_c - rt_p) / rt_p > tol_rel:
            reasons.append(
                f"throat radius mismatch (contour={rt_c:.4f}, param={rt_p:.4f})"
            )
    return ValidationResult(len(reasons) == 0, reasons)


def monotonize(contour: np.ndarray) -> np.ndarray:
    """Project a contour to the nearest physically valid (V-shaped) profile.

    Uses cumulative min before the throat and cumulative max after, which is
    a non-iterative form of isotonic regression for the unimodal constraint.
    """
    c = np.asarray(contour, dtype=np.float32).copy()
    i = int(np.argmin(c))
    if i > 0:
        # Pre-throat: must be non-increasing left→right.
        # Right-to-left cumulative max removes dips while staying close to original.
        c[: i + 1] = np.maximum.accumulate(c[: i + 1][::-1])[::-1]
    if i < len(c) - 1:
        # Post-throat: must be non-decreasing → left-to-right cumulative max.
        c[i:] = np.maximum.accumulate(c[i:])
    return c


def infer_params_from_contour(
    contour: np.ndarray,
    *,
    nozzle_length: float | None = None,
    type_idx: int = 1,  # default to rao
) -> np.ndarray:
    """Reconstruct a parameter vector from a raw contour.

    Used by the user-data ingestion path when params are missing.
    """
    p = np.zeros(PARAM_DIM, dtype=np.float32)
    i = throat_index(contour)
    rt = float(contour[i])
    re = float(contour[-1])
    rc = float(contour[0])
    eps = (re / rt) ** 2 if rt > 0 else 0.0
    nlen = float(nozzle_length) if nozzle_length is not None else 1.0

    # Approximate fractional positions
    n = len(contour)
    chamber_frac = max(1, int(0.1 * n)) / n  # crude default
    conv_frac = max(0, (i / n) - chamber_frac)
    chamber_len = chamber_frac * nlen
    conv_len = conv_frac * nlen

    # Crude angle estimates from end-points of each section
    if conv_len > 0:
        conv_ang = float(np.degrees(np.arctan2(rc - rt, conv_len)))
    else:
        conv_ang = 30.0
    div_len = max(1e-6, nlen - chamber_len - conv_len)
    init_div_ang = float(
        np.degrees(np.arctan2(contour[min(i + 4, n - 1)] - rt, div_len * 0.05))
    )
    exit_ang = float(
        np.degrees(np.arctan2(re - contour[max(n - 5, 0)], div_len * 0.05))
    )

    p[IDX_THROAT_R] = rt
    p[IDX_EPS] = eps
    p[IDX_CHAMBER_R] = rc
    p[IDX_CHAMBER_L] = chamber_len
    p[IDX_CONV_ANG] = float(np.clip(conv_ang, 5.0, 75.0))
    p[IDX_INIT_DIV_ANG] = float(np.clip(init_div_ang, 1.0, 60.0))
    p[IDX_EXIT_ANG] = float(np.clip(exit_ang, 1.0, 30.0))
    p[IDX_NOZZLE_LEN] = nlen
    p[IDX_TYPE_START + int(type_idx)] = 1.0
    return p
