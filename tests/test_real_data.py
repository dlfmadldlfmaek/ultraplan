"""Tests for the real engine reference loader."""
from pathlib import Path

import numpy as np

from nozzle_gen import CONTOUR_LEN, PARAM_DIM
from nozzle_gen.cfd.quasi1d import analyze_nozzle
from nozzle_gen.data.loaders import load_reference_nozzles
from nozzle_gen.physics.checks import validate

REF = Path(__file__).parent.parent / "data" / "reference" / "real_nozzles.csv"


def test_reference_csv_exists():
    assert REF.exists(), f"missing {REF}"


def test_reference_loads_with_correct_shape():
    p, c = load_reference_nozzles(REF, augment=2)
    assert p.shape[1] == PARAM_DIM
    assert c.shape[1] == CONTOUR_LEN
    assert len(p) == len(c)
    # 12 engines × 2 augmentations
    assert len(p) == 24


def test_reference_contours_pass_validator():
    p, c = load_reference_nozzles(REF, augment=4, jitter=0.02)
    pass_count = 0
    for i in range(len(c)):
        if validate(p[i], c[i]).ok:
            pass_count += 1
    # At least 80% should pass with mild jitter
    assert pass_count / len(c) >= 0.8


def test_reference_quasi1d_in_realistic_isp_range():
    p, c = load_reference_nozzles(REF, augment=1, jitter=0.0)
    # Use kerolox-ish defaults; the model is just a sanity range check.
    isps = []
    for i in range(len(c)):
        res = analyze_nozzle(c[i], gamma=1.2, T_chamber=3500.0, P_chamber=10e6, MW=22.0)
        isps.append(res.Isp_vacuum_s)
    isps = np.array(isps)
    # Real engines (kerolox/hydrolox) cluster in 280-470s vacuum.
    assert isps.min() > 250.0
    assert isps.max() < 500.0
