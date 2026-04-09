import numpy as np

from nozzle_gen import CONTOUR_LEN
from nozzle_gen.data.synthetic import rao
from nozzle_gen.physics.checks import (
    expansion_ratio,
    infer_params_from_contour,
    is_monotonic_post_throat,
    throat_index,
    validate,
)


def test_validate_good_sample():
    rng = np.random.default_rng(7)
    p, c = rao.sample(rng)
    res = validate(p, c)
    assert res.ok, res.reasons


def test_validate_bad_contour():
    c = np.ones(CONTOUR_LEN, dtype=np.float32)
    c[10] = -1.0  # negative radius
    res = validate(None, c)
    assert not res.ok


def test_throat_and_eps():
    c = np.linspace(1.0, 0.5, 64).tolist() + np.linspace(0.5, 2.0, 64).tolist()
    c = np.array(c, dtype=np.float32)
    assert throat_index(c) == 63
    assert is_monotonic_post_throat(c)
    eps = expansion_ratio(c)
    assert eps == (2.0 / 0.5) ** 2


def test_infer_params_from_contour():
    rng = np.random.default_rng(0)
    _, c = rao.sample(rng)
    p = infer_params_from_contour(c, nozzle_length=1.0)
    assert p.shape == (12,)
    assert p[0] > 0  # throat radius
    assert p[1] > 1.0  # expansion ratio
