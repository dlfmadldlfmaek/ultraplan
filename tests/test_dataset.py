import numpy as np

from nozzle_gen.data.normalize import (
    denormalize_contour,
    denormalize_params,
    fit_stats,
    normalize_contour,
    normalize_params,
)


def test_normalize_round_trip():
    rng = np.random.default_rng(0)
    params = rng.normal(size=(64, 12)).astype(np.float32) * 3.0 + 1.0
    contours = rng.normal(size=(64, 128)).astype(np.float32) * 0.1 + 0.5
    stats = fit_stats(params, contours)

    pn = normalize_params(params, stats)
    cn = normalize_contour(contours, stats)
    assert pn.shape == params.shape
    assert cn.shape == contours.shape

    p_back = denormalize_params(pn, stats)
    c_back = denormalize_contour(cn, stats)
    np.testing.assert_allclose(p_back, params, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(c_back, contours, rtol=1e-4, atol=1e-4)


def test_dataset_from_synthetic(tmp_path):
    from nozzle_gen.data.dataset import NozzleDataset, build_or_load_stats
    from nozzle_gen.data.synthetic import conical

    rng = np.random.default_rng(0)
    params = np.stack([conical.sample(rng)[0] for _ in range(32)])
    contours = np.stack([conical.sample(rng)[1] for _ in range(32)])
    npz = tmp_path / "syn.npz"
    np.savez(npz, params=params, contours=contours)
    stats_path = tmp_path / "stats.json"

    sources = [{"kind": "npz", "path": str(npz), "weight": 1.0}]
    stats, _, _ = build_or_load_stats(sources, stats_path)
    ds = NozzleDataset(sources, stats)
    assert len(ds) == 32
    p, c = ds[0]
    assert p.shape == (12,)
    assert c.shape == (1, 128)
