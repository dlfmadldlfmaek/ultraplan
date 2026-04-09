"""NozzleDataset combining synthetic NPZ and user-provided sources."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from .loaders import load_reference_nozzles, load_user_csv, load_user_npz
from .normalize import Stats, normalize_contour, normalize_params


def _load_source(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    kind = spec.get("kind", "npz")
    path = spec["path"]
    if kind == "npz":
        return load_user_npz(path)
    if kind == "csv":
        return load_user_csv(path)
    if kind == "reference":
        augment = int(spec.get("augment", 64))
        return load_reference_nozzles(path, augment=augment)
    raise ValueError(f"unknown source kind: {kind}")


def _apply_weight(
    arrays: tuple[np.ndarray, np.ndarray], weight: float
) -> tuple[np.ndarray, np.ndarray]:
    if weight == 1.0:
        return arrays
    p, c = arrays
    n = max(1, int(round(len(p) * weight)))
    if n == len(p):
        return p, c
    if n < len(p):
        idx = np.random.default_rng(0).choice(len(p), size=n, replace=False)
        return p[idx], c[idx]
    reps = (n + len(p) - 1) // len(p)
    p2 = np.tile(p, (reps, 1))[:n]
    c2 = np.tile(c, (reps, 1))[:n]
    return p2, c2


class NozzleDataset(Dataset):
    def __init__(self, sources: Iterable[dict], stats: Stats):
        all_p: list[np.ndarray] = []
        all_c: list[np.ndarray] = []
        for spec in sources:
            p, c = _load_source(spec)
            p, c = _apply_weight((p, c), float(spec.get("weight", 1.0)))
            all_p.append(p)
            all_c.append(c)
        if not all_p:
            raise ValueError("NozzleDataset got no sources")
        self.params_raw = np.concatenate(all_p, axis=0).astype(np.float32)
        self.contours_raw = np.concatenate(all_c, axis=0).astype(np.float32)
        self.stats = stats
        self.params = normalize_params(self.params_raw, stats)
        self.contours = normalize_contour(self.contours_raw, stats)

    def __len__(self) -> int:
        return len(self.params)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.params[idx]),
            torch.from_numpy(self.contours[idx]).unsqueeze(0),  # (1, L)
        )

    def raw(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        return self.params_raw[idx], self.contours_raw[idx]


def build_or_load_stats(
    sources: list[dict], stats_path: str | Path
) -> tuple[Stats, np.ndarray, np.ndarray]:
    """Load all sources once, fit stats if missing, return (stats, params, contours)."""
    from .normalize import fit_stats

    all_p: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    for spec in sources:
        p, c = _load_source(spec)
        all_p.append(p)
        all_c.append(c)
    params = np.concatenate(all_p, axis=0)
    contours = np.concatenate(all_c, axis=0)
    sp = Path(stats_path)
    if sp.exists():
        stats = Stats.load(sp)
    else:
        stats = fit_stats(params, contours)
        stats.save(sp)
    return stats, params, contours
