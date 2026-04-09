"""User data ingestion hooks."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from nozzle_gen import CONTOUR_LEN, PARAM_DIM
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


def load_user_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load contours from a CSV (one row per nozzle, columns = radii)."""
    arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    contours = _resample_contour(arr)
    params = np.stack([infer_params_from_contour(c) for c in contours], axis=0)
    return params, contours
