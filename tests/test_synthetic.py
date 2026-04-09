import numpy as np

from nozzle_gen import CONTOUR_LEN, PARAM_DIM
from nozzle_gen.data.synthetic import conical, rao, tic
from nozzle_gen.physics.checks import (
    expansion_ratio,
    is_monotonic_post_throat,
    is_monotonic_pre_throat,
    throat_index,
)


def _check_sample(sampler):
    rng = np.random.default_rng(123)
    for _ in range(20):
        p, c = sampler(rng)
        assert p.shape == (PARAM_DIM,)
        assert c.shape == (CONTOUR_LEN,)
        assert np.all(np.isfinite(c))
        assert np.all(c > 0)
        # throat is interior (not at index 0)
        i = throat_index(c)
        assert 0 < i < len(c) - 1
        assert is_monotonic_pre_throat(c)
        assert is_monotonic_post_throat(c)
        # expansion ratio matches param within 30%
        eps_c = expansion_ratio(c)
        eps_p = float(p[1])
        assert abs(eps_c - eps_p) / eps_p < 0.3


def test_conical():
    _check_sample(conical.sample)


def test_rao():
    _check_sample(rao.sample)


def test_tic():
    _check_sample(tic.sample)
