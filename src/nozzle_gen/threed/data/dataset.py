"""3D nozzle dataset (NPZ source only for MVP)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from nozzle_gen.threed import NTHETA, NX, PARAM_DIM_3D

from .normalize import (
    Stats3D,
    fit_stats,
    normalize_contour,
    normalize_params,
)


def _load_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    if "params" not in data or "contours" not in data:
        raise ValueError(f"{path} missing 'params' or 'contours'")
    p = np.asarray(data["params"], dtype=np.float32)
    c = np.asarray(data["contours"], dtype=np.float32)
    if p.shape[1] != PARAM_DIM_3D:
        raise ValueError(f"params dim {p.shape[1]} != {PARAM_DIM_3D}")
    if c.shape[1:] != (NTHETA, NX):
        raise ValueError(f"contours shape {c.shape[1:]} != ({NTHETA}, {NX})")
    return p, c


def build_or_load_stats(sources: list[dict], stats_path: str | Path) -> tuple[Stats3D, np.ndarray, np.ndarray]:
    all_p, all_c = [], []
    for spec in sources:
        if spec.get("kind", "npz_3d") not in ("npz", "npz_3d"):
            raise ValueError(f"3D dataset only supports npz_3d sources, got {spec}")
        p, c = _load_npz(spec["path"])
        all_p.append(p)
        all_c.append(c)
    params = np.concatenate(all_p, axis=0)
    contours = np.concatenate(all_c, axis=0)
    sp = Path(stats_path)
    if sp.exists():
        stats = Stats3D.load(sp)
    else:
        stats = fit_stats(params, contours)
        stats.save(sp)
    return stats, params, contours


class NozzleDataset3D(Dataset):
    def __init__(self, sources: list[dict], stats: Stats3D):
        all_p, all_c = [], []
        for spec in sources:
            p, c = _load_npz(spec["path"])
            weight = float(spec.get("weight", 1.0))
            if weight != 1.0:
                n = max(1, int(round(len(p) * weight)))
                if n != len(p):
                    rng = np.random.default_rng(0)
                    if n < len(p):
                        idx = rng.choice(len(p), size=n, replace=False)
                        p = p[idx]
                        c = c[idx]
                    else:
                        reps = (n + len(p) - 1) // len(p)
                        p = np.tile(p, (reps, 1))[:n]
                        c = np.tile(c, (reps, 1, 1))[:n]
            all_p.append(p)
            all_c.append(c)
        self.params_raw = np.concatenate(all_p, axis=0)
        self.contours_raw = np.concatenate(all_c, axis=0)
        self.stats = stats
        self.params = normalize_params(self.params_raw, stats)
        self.contours = normalize_contour(self.contours_raw, stats)

    def __len__(self) -> int:
        return len(self.params)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.params[idx]),
            torch.from_numpy(self.contours[idx]).unsqueeze(0),  # (1, NTHETA, NX)
        )
