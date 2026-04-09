"""User data ingestion hooks."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from nozzle_gen import (
    CONTOUR_LEN,
    IDX_CHAMBER_L,
    IDX_CHAMBER_R,
    IDX_CONV_ANG,
    IDX_EPS,
    IDX_EXIT_ANG,
    IDX_INIT_DIV_ANG,
    IDX_NOZZLE_LEN,
    IDX_THROAT_R,
    IDX_TYPE_START,
    PARAM_DIM,
)
from nozzle_gen.data.synthetic.common import assemble_contour
from nozzle_gen.data.synthetic.rao import _bell_profile
from nozzle_gen.physics.checks import infer_params_from_contour


def _resample_contour(c: np.ndarray, n: int = CONTOUR_LEN) -> np.ndarray:
    if c.shape[-1] == n:
        return c.astype(np.float32)
    src = np.linspace(0.0, 1.0, c.shape[-1])
    dst = np.linspace(0.0, 1.0, n)
    if c.ndim == 1:
        return np.interp(dst, src, c).astype(np.float32)
    out = np.empty((c.shape[0], n), dtype=np.float32)
    for i in range(c.shape[0]):
        out[i] = np.interp(dst, src, c[i])
    return out


def load_user_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (params, contours) from an NPZ file.

    The file must contain at least a "contours" array. "params" is optional;
    if missing it will be inferred from each contour.
    """
    data = np.load(path)
    if "contours" not in data:
        raise ValueError(f"{path} missing 'contours' key")
    contours = _resample_contour(np.asarray(data["contours"], dtype=np.float32))
    if "params" in data:
        params = np.asarray(data["params"], dtype=np.float32)
        if params.shape[-1] != PARAM_DIM:
            raise ValueError(
                f"params last dim {params.shape[-1]} != PARAM_DIM={PARAM_DIM}"
            )
    else:
        params = np.stack([infer_params_from_contour(c) for c in contours], axis=0)
    return params, contours


def load_reference_nozzles(
    path: str | Path,
    *,
    augment: int = 8,
    jitter: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load curated real engine parameters and reconstruct contours.

    Each CSV row is expanded into ``augment`` jittered copies (small random
    perturbations of throat radius, angles, lengths) so the model sees more
    than ~10 raw samples while still being anchored to real engine geometry.
    """
    path = Path(path)
    if rng is None:
        rng = np.random.default_rng(0)

    rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    params_list: list[np.ndarray] = []
    contours_list: list[np.ndarray] = []
    for row in rows:
        rt = float(row["throat_radius_m"])
        eps = float(row["expansion_ratio"])
        chamber_r = float(row["chamber_radius_m"])
        chamber_l = float(row["chamber_length_m"])
        conv_ang = 35.0  # typical convergent half-angle
        init_div = float(row["initial_div_angle_deg"])
        exit_ang = float(row["exit_angle_deg"])
        nozzle_len = float(row["nozzle_length_m"])

        for _ in range(max(1, augment)):
            j = lambda v, s=jitter: float(v * (1.0 + rng.normal(0.0, s)))
            rt_j = max(0.005, j(rt))
            eps_j = max(2.0, j(eps))
            chamber_r_j = max(rt_j * 1.5, j(chamber_r))
            chamber_l_j = max(0.05, j(chamber_l))
            conv_ang_j = float(np.clip(conv_ang + rng.normal(0.0, 3.0), 20.0, 50.0))
            init_div_j = float(np.clip(init_div + rng.normal(0.0, 1.0), 15.0, 45.0))
            exit_ang_j = float(np.clip(exit_ang + rng.normal(0.0, 0.7), 2.0, 14.0))
            nozzle_len_j = max(0.1, j(nozzle_len))
            exit_r = rt_j * np.sqrt(eps_j)

            div_profile = _bell_profile(rt_j, exit_r, init_div_j, exit_ang_j, n=64)
            conv_len = (chamber_r_j - rt_j) / np.tan(np.deg2rad(conv_ang_j))
            div_len_target = max(1e-3, nozzle_len_j - chamber_l_j - conv_len)
            total = chamber_l_j + conv_len + div_len_target
            chamber_frac = chamber_l_j / total
            conv_frac = conv_len / total

            contour = assemble_contour(
                chamber_r=chamber_r_j,
                throat_r=rt_j,
                exit_r=exit_r,
                chamber_frac=chamber_frac,
                conv_frac=conv_frac,
                div_profile=div_profile,
            )
            p = np.zeros(PARAM_DIM, dtype=np.float32)
            p[IDX_THROAT_R] = rt_j
            p[IDX_EPS] = eps_j
            p[IDX_CHAMBER_R] = chamber_r_j
            p[IDX_CHAMBER_L] = chamber_l_j
            p[IDX_CONV_ANG] = conv_ang_j
            p[IDX_INIT_DIV_ANG] = init_div_j
            p[IDX_EXIT_ANG] = exit_ang_j
            p[IDX_NOZZLE_LEN] = total
            # Real engines map to "rao" type by convention.
            p[IDX_TYPE_START + 1] = 1.0

            params_list.append(p)
            contours_list.append(contour)

    return (
        np.stack(params_list, axis=0).astype(np.float32),
        np.stack(contours_list, axis=0).astype(np.float32),
    )


def load_user_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load contours from a CSV (one row per nozzle, columns = radii)."""
    arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    contours = _resample_contour(arr)
    params = np.stack([infer_params_from_contour(c) for c in contours], axis=0)
    return params, contours
