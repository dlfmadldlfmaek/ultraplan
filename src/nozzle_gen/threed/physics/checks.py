"""Physics validation for 3D nozzle contours r(theta, x)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nozzle_gen.threed import (
    IDX_EPS,
    IDX_THROAT_R,
    NTHETA,
    NX,
)


def cross_section_area(contour: np.ndarray) -> np.ndarray:
    """Per-axial-station area: A(x) = (1/2) ∫ r²(θ, x) dθ.

    Computed via the trapezoidal/midpoint rule on a uniform theta grid.
    """
    if contour.ndim != 2:
        raise ValueError(f"expected (NTHETA, NX) contour, got shape {contour.shape}")
    n_theta = contour.shape[0]
    dtheta = 2.0 * np.pi / n_theta
    return 0.5 * np.sum(contour ** 2, axis=0) * dtheta  # (NX,)


def equivalent_radius(contour: np.ndarray) -> np.ndarray:
    """sqrt(A(x) / pi) — radius of an axisymmetric nozzle with the same area."""
    A = cross_section_area(contour)
    return np.sqrt(np.maximum(A, 0.0) / np.pi)


def throat_index(contour: np.ndarray) -> int:
    return int(np.argmin(cross_section_area(contour)))


def expansion_ratio(contour: np.ndarray) -> float:
    A = cross_section_area(contour)
    i = int(np.argmin(A))
    if A[i] <= 1e-12:
        return 0.0
    return float(A[-1] / A[i])


def is_monotonic_pre_throat(contour: np.ndarray, rel_tol: float = 0.03) -> bool:
    A = cross_section_area(contour)
    i = int(np.argmin(A))
    if i < 2:
        return False
    pre = A[: i + 1]
    span = float(A.max() - A.min())
    tol = max(rel_tol * span, 1e-9)
    return bool(np.all(np.diff(pre) <= tol))


def is_monotonic_post_throat(contour: np.ndarray, rel_tol: float = 0.03) -> bool:
    A = cross_section_area(contour)
    i = int(np.argmin(A))
    if i >= len(A) - 2:
        return False
    post = A[i:]
    span = float(A.max() - A.min())
    tol = max(rel_tol * span, 1e-9)
    return bool(np.all(np.diff(post) >= -tol))


@dataclass
class ValidationResult3D:
    ok: bool
    reasons: list[str]


def validate(
    params: np.ndarray | None,
    contour: np.ndarray,
    *,
    tol_rel: float = 0.30,
) -> ValidationResult3D:
    reasons: list[str] = []
    if contour.shape != (NTHETA, NX):
        reasons.append(f"contour shape {contour.shape} != ({NTHETA}, {NX})")
        return ValidationResult3D(False, reasons)
    if not np.all(np.isfinite(contour)):
        reasons.append("non-finite values in contour")
    if np.any(contour <= 0):
        reasons.append("non-positive radius")
    if not is_monotonic_pre_throat(contour):
        reasons.append("area not monotonically decreasing before throat")
    if not is_monotonic_post_throat(contour):
        reasons.append("area not monotonically increasing after throat")

    if params is not None:
        eps_c = expansion_ratio(contour)
        eps_p = float(params[IDX_EPS])
        if eps_p > 0 and abs(eps_c - eps_p) / eps_p > tol_rel:
            reasons.append(f"expansion ratio mismatch (contour={eps_c:.2f} param={eps_p:.2f})")
        # Compare equivalent throat radius
        eq_r = equivalent_radius(contour)
        i = int(np.argmin(eq_r))
        rt_p = float(params[IDX_THROAT_R])
        if rt_p > 0 and abs(eq_r[i] - rt_p) / rt_p > tol_rel:
            reasons.append(f"throat radius mismatch (eq={eq_r[i]:.4f} param={rt_p:.4f})")
    return ValidationResult3D(len(reasons) == 0, reasons)


def monotonize(contour: np.ndarray) -> np.ndarray:
    """Project a 3D contour so that A(x) is V-shaped (unimodal at the throat).

    For each theta slice we apply the same isotonic-style projection used in 1D,
    but anchored to the global throat index from the area profile so all slices
    share the throat axially.
    """
    c = np.asarray(contour, dtype=np.float32).copy()
    A = cross_section_area(c)
    i = int(np.argmin(A))
    if i > 0:
        # Pre-throat: each slice non-increasing → right-to-left cumulative max
        for ti in range(c.shape[0]):
            seg = c[ti, : i + 1]
            c[ti, : i + 1] = np.maximum.accumulate(seg[::-1])[::-1]
    if i < c.shape[1] - 1:
        for ti in range(c.shape[0]):
            seg = c[ti, i:]
            c[ti, i:] = np.maximum.accumulate(seg)
    return c
