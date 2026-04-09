"""Tests for the 3D nozzle subpackage."""
import numpy as np
import pytest
import torch

from nozzle_gen.threed import NTHETA, NX, PARAM_DIM_3D
from nozzle_gen.threed.data.normalize import (
    Stats3D,
    denormalize_contour,
    fit_stats,
    normalize_contour,
)
from nozzle_gen.threed.data.synthetic import axisymmetric, lobed, scarfed
from nozzle_gen.threed.models.losses import vae_loss
from nozzle_gen.threed.models.vae import NozzleVAE3D
from nozzle_gen.threed.physics.checks import (
    cross_section_area,
    expansion_ratio,
    monotonize,
    throat_index,
    validate,
)


def _check_sample(sampler):
    rng = np.random.default_rng(42)
    for _ in range(10):
        p, c = sampler(rng)
        assert p.shape == (PARAM_DIM_3D,)
        assert c.shape == (NTHETA, NX)
        assert np.all(np.isfinite(c))
        assert np.all(c > 0)
        # Throat must be in interior
        i = throat_index(c)
        assert 0 < i < NX - 1
        # Expansion ratio matches param within 30%
        eps_c = expansion_ratio(c)
        eps_p = float(p[1])
        assert abs(eps_c - eps_p) / eps_p < 0.3


def test_axisymmetric_generator():
    _check_sample(axisymmetric.sample)


def test_scarfed_generator():
    _check_sample(scarfed.sample)


def test_lobed_generator():
    _check_sample(lobed.sample)


def test_axisymmetric_is_constant_in_theta():
    rng = np.random.default_rng(0)
    p, c = axisymmetric.sample(rng)
    # Every theta column should be identical
    for ti in range(1, NTHETA):
        np.testing.assert_allclose(c[ti], c[0])


def test_lobed_has_theta_variation():
    rng = np.random.default_rng(1)
    _, c = lobed.sample(rng)
    # Std along theta at the exit should be > 0
    assert c[:, -1].std() > 1e-3


def test_scarfed_validates_after_monotonize():
    rng = np.random.default_rng(2)
    for _ in range(5):
        p, c = scarfed.sample(rng)
        c2 = monotonize(c)
        res = validate(p, c2)
        assert res.ok, res.reasons


def test_normalize_round_trip():
    rng = np.random.default_rng(0)
    params = rng.normal(size=(32, PARAM_DIM_3D)).astype(np.float32)
    contours = rng.normal(size=(32, NTHETA, NX)).astype(np.float32) * 0.5 + 1.0
    stats = fit_stats(params, contours)
    cn = normalize_contour(contours, stats)
    cb = denormalize_contour(cn, stats)
    np.testing.assert_allclose(cb, contours, rtol=1e-4, atol=1e-4)


def test_vae3d_forward_backward():
    m = NozzleVAE3D(param_dim=15, ntheta=16, nx=128, z_dim=32)
    p = torch.randn(4, 15)
    c = torch.randn(4, 1, 16, 128)
    out = m(p, c)
    assert out.p_hat.shape == (4, 15)
    assert out.c_hat.shape == (4, 1, 16, 128)
    losses = vae_loss(out, p, c, beta=0.5, lambda_p=1.0, lambda_phys=0.0)
    assert torch.isfinite(losses.total)
    losses.total.backward()


def test_cross_section_area_axisym():
    # axisymmetric r=R: A = pi * R²
    R = 0.5
    c = np.full((16, 64), R, dtype=np.float32)
    A = cross_section_area(c)
    assert np.allclose(A, np.pi * R ** 2, rtol=1e-4)


def test_validate_bad_contour():
    c = np.full((NTHETA, NX), 0.5, dtype=np.float32)
    c[0, 30] = -1.0
    res = validate(None, c)
    assert not res.ok
