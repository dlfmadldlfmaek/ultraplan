"""Tests for the quasi-1D CFD module against textbook values."""
import numpy as np
import pytest

from nozzle_gen.cfd.quasi1d import (
    analyze_nozzle,
    area_mach_subsonic,
    area_mach_supersonic,
    c_star,
    gamma_function,
    isentropic_p_ratio,
    isentropic_T_ratio,
    thrust_coefficient,
)


def test_area_mach_supersonic_textbook_gamma14():
    # Anderson, Modern Compressible Flow, Table A.1: gamma=1.4, A/A*=10 → M ≈ 3.917
    M = area_mach_supersonic(10.0, gamma=1.4)
    assert M == pytest.approx(3.917, rel=5e-3)


def test_area_mach_supersonic_choked():
    # A/A* = 1 → M = 1
    M = area_mach_supersonic(1.0, gamma=1.4)
    assert M == pytest.approx(1.0, abs=1e-3)


def test_area_mach_subsonic_textbook():
    # A/A*=2, gamma=1.4 → M ≈ 0.3059 subsonic
    M = area_mach_subsonic(2.0, gamma=1.4)
    assert M == pytest.approx(0.3059, rel=1e-2)


def test_isentropic_ratios():
    # M=1, gamma=1.4: p/p0 = 0.5283, T/T0 = 0.8333
    assert isentropic_p_ratio(1.0, 1.4) == pytest.approx(0.5283, rel=1e-3)
    assert isentropic_T_ratio(1.0, 1.4) == pytest.approx(0.8333, rel=1e-3)


def test_gamma_function_known():
    # Γ(1.4) ≈ 0.6847, Γ(1.2) ≈ 0.6485
    assert gamma_function(1.4) == pytest.approx(0.6847, rel=1e-3)
    assert gamma_function(1.2) == pytest.approx(0.6485, rel=1e-3)


def test_c_star_LOX_RP1():
    # Typical kerolox: T0=3500K, MW=22 → R=378 J/kg/K, gamma=1.2
    # c* ≈ sqrt(378*3500)/0.6485 ≈ 1772 m/s (in the ballpark of real engines ~1715-1800)
    cs = c_star(378.0, 3500.0, 1.2)
    assert 1500.0 < cs < 2100.0


def test_thrust_coefficient_vacuum_eps_50():
    # ε=50, γ=1.2, vacuum: Cf typically ~1.85
    pe_pc = 0.001  # very low for ε=50
    cf = thrust_coefficient(50.0, pe_pc, 1.2, pa_pc=0.0)
    assert 1.5 < cf < 2.2


def test_analyze_nozzle_smoke():
    # Build a simple converging-diverging contour: chamber 1m, throat 0.3m, exit 1.5m
    n = 64
    pre = np.linspace(1.0, 0.3, n)
    post = np.linspace(0.3, 1.5, n)
    contour = np.concatenate([pre, post])

    res = analyze_nozzle(contour, gamma=1.2, T_chamber=3500.0, P_chamber=10e6, MW=22.0)
    # Expansion ratio = (1.5/0.3)^2 = 25
    assert res.expansion_ratio == pytest.approx(25.0, rel=1e-3)
    # Exit Mach should be supersonic
    assert res.exit_mach > 2.5
    # Vacuum Isp for kerolox-like ε=25 should be in 280-340s ballpark
    assert 250.0 < res.Isp_vacuum_s < 360.0
    # Sea-level Isp lower than vacuum
    assert res.Isp_sealevel_s < res.Isp_vacuum_s


def test_analyze_handles_2d_contour():
    # 2D contour (theta, x) — axisymmetric case should give same answer as 1D
    n_theta, n_x = 16, 64
    base = np.concatenate([np.linspace(1.0, 0.3, 32), np.linspace(0.3, 1.2, 32)])
    contour_2d = np.broadcast_to(base, (n_theta, n_x)).copy()
    res2 = analyze_nozzle(contour_2d, gamma=1.2)
    res1 = analyze_nozzle(base, gamma=1.2)
    assert res2.expansion_ratio == pytest.approx(res1.expansion_ratio, rel=1e-3)
    assert res2.exit_mach == pytest.approx(res1.exit_mach, rel=1e-3)
