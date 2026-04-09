"""Quasi-1D isentropic rocket nozzle analysis.

Implements the standard textbook (Sutton, Anderson) area-Mach relation,
isentropic flow ratios, characteristic velocity c*, thrust coefficient Cf,
and specific impulse Isp.

This is NOT a true 3D CFD code (SU2/OpenFOAM style); it is the standard
first-order engineering tool used for nozzle preliminary design and is
widely accepted as the baseline for rocket performance estimation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

R_UNIVERSAL = 8314.46  # J / (kmol K)
G0 = 9.80665           # m / s^2
P_ATM = 101325.0       # Pa  (sea level)


def gamma_function(gamma: float) -> float:
    r"""Vandenkerckhove function Γ(γ).

    Γ(γ) = √γ · (2/(γ+1))^((γ+1)/(2(γ-1)))
    """
    g = gamma
    return float(np.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0))))


def _area_mach_residual(M: float, area_ratio: float, gamma: float) -> float:
    g = gamma
    inner = (2.0 / (g + 1.0)) * (1.0 + (g - 1.0) / 2.0 * M * M)
    return (1.0 / M) * inner ** ((g + 1.0) / (2.0 * (g - 1.0))) - area_ratio


def area_mach_supersonic(area_ratio: float, gamma: float = 1.2,
                         tol: float = 1e-8, max_iter: int = 200) -> float:
    """Solve A/A* = f(M) for supersonic Mach (M > 1) via bisection."""
    if area_ratio <= 1.0:
        return 1.0
    lo, hi = 1.0001, 60.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        v = _area_mach_residual(mid, area_ratio, gamma)
        if abs(v) < tol:
            return float(mid)
        if v < 0.0:
            lo = mid
        else:
            hi = mid
    return float(mid)


def area_mach_subsonic(area_ratio: float, gamma: float = 1.2,
                       tol: float = 1e-8, max_iter: int = 200) -> float:
    """Solve A/A* = f(M) for subsonic Mach (0 < M < 1) via bisection."""
    if area_ratio <= 1.0:
        return 1.0
    lo, hi = 1e-4, 0.9999
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        v = _area_mach_residual(mid, area_ratio, gamma)
        if abs(v) < tol:
            return float(mid)
        if v > 0.0:
            lo = mid
        else:
            hi = mid
    return float(mid)


def isentropic_p_ratio(M: float, gamma: float) -> float:
    """p / p_total."""
    g = gamma
    return float((1.0 + (g - 1.0) / 2.0 * M * M) ** (-g / (g - 1.0)))


def isentropic_T_ratio(M: float, gamma: float) -> float:
    """T / T_total."""
    g = gamma
    return float(1.0 / (1.0 + (g - 1.0) / 2.0 * M * M))


def c_star(R_specific: float, T_chamber: float, gamma: float) -> float:
    """Characteristic velocity c* (m/s)."""
    return float(np.sqrt(R_specific * T_chamber) / gamma_function(gamma))


def thrust_coefficient(eps: float, pe_pc: float, gamma: float,
                       pa_pc: float = 0.0) -> float:
    """Thrust coefficient Cf.

    Cf = √[ (2γ²/(γ-1)) · (2/(γ+1))^((γ+1)/(γ-1)) · (1 - (pe/pc)^((γ-1)/γ)) ]
       + (pe/pc - pa/pc) · ε
    """
    g = gamma
    term = (2.0 * g * g / (g - 1.0)) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0))
    term *= max(0.0, 1.0 - pe_pc ** ((g - 1.0) / g))
    cf_mom = float(np.sqrt(term))
    cf_pres = float((pe_pc - pa_pc) * eps)
    return cf_mom + cf_pres


@dataclass
class NozzleAnalysis:
    expansion_ratio: float
    throat_radius_m: float
    exit_radius_m: float
    exit_mach: float
    exit_velocity_m_s: float
    exit_pressure_ratio: float       # pe / pc
    exit_temperature_K: float
    c_star_m_s: float
    Cf_vacuum: float
    Cf_sealevel: float
    Isp_vacuum_s: float
    Isp_sealevel_s: float
    gamma: float
    T_chamber_K: float
    P_chamber_Pa: float
    R_specific: float

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_nozzle(
    contour: np.ndarray,
    *,
    gamma: float = 1.2,
    T_chamber: float = 3500.0,
    P_chamber: float = 7e6,
    MW: float = 22.0,
    P_ambient: float = P_ATM,
) -> NozzleAnalysis:
    """Quasi-1D isentropic analysis of an axisymmetric nozzle.

    Parameters
    ----------
    contour : (N,) ndarray
        Axisymmetric radius profile r(x) in meters.
    gamma : float
        Ratio of specific heats of the exhaust (default 1.2 for hot rocket gases).
    T_chamber : float
        Combustion chamber stagnation temperature [K].
    P_chamber : float
        Combustion chamber stagnation pressure [Pa].
    MW : float
        Mean molecular weight of exhaust [kg/kmol]. ~22 for kerolox, ~14 for hydrolox.
    P_ambient : float
        Ambient pressure for sea-level Cf [Pa].

    Returns
    -------
    NozzleAnalysis
    """
    contour = np.asarray(contour, dtype=np.float64)
    if contour.ndim != 1:
        # If a 2D (theta, x) field is passed, convert to equivalent axisymmetric
        # via area-equivalent radius along x.
        A_x = 0.5 * np.trapezoid(contour ** 2, dx=2.0 * np.pi / contour.shape[0], axis=0)
        contour = np.sqrt(A_x / np.pi)

    A = np.pi * contour ** 2
    throat_idx = int(np.argmin(A))
    A_throat = float(A[throat_idx])
    A_exit = float(A[-1])
    eps = A_exit / max(A_throat, 1e-12)
    rt = float(contour[throat_idx])
    re = float(contour[-1])

    Me = area_mach_supersonic(eps, gamma=gamma)
    pe_pc = isentropic_p_ratio(Me, gamma)
    Te = T_chamber * isentropic_T_ratio(Me, gamma)

    R_spec = R_UNIVERSAL / MW
    Ve = float(Me * np.sqrt(gamma * R_spec * Te))
    cstar = c_star(R_spec, T_chamber, gamma)

    pa_pc = P_ambient / P_chamber
    Cf_vac = thrust_coefficient(eps, pe_pc, gamma, pa_pc=0.0)
    Cf_sl = thrust_coefficient(eps, pe_pc, gamma, pa_pc=pa_pc)

    Isp_vac = Cf_vac * cstar / G0
    Isp_sl = Cf_sl * cstar / G0

    return NozzleAnalysis(
        expansion_ratio=eps,
        throat_radius_m=rt,
        exit_radius_m=re,
        exit_mach=float(Me),
        exit_velocity_m_s=Ve,
        exit_pressure_ratio=float(pe_pc),
        exit_temperature_K=float(Te),
        c_star_m_s=cstar,
        Cf_vacuum=Cf_vac,
        Cf_sealevel=Cf_sl,
        Isp_vacuum_s=Isp_vac,
        Isp_sealevel_s=Isp_sl,
        gamma=gamma,
        T_chamber_K=T_chamber,
        P_chamber_Pa=P_chamber,
        R_specific=R_spec,
    )
