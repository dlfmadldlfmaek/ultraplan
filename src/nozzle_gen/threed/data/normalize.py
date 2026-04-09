"""Normalization for 3D nozzle dataset."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_EPS = 1e-6


@dataclass
class Stats3D:
    param_mean: np.ndarray  # (P,)
    param_std: np.ndarray   # (P,)
    contour_mean: np.ndarray  # (NTHETA, NX)
    contour_std: np.ndarray   # (NTHETA, NX)

    def to_dict(self) -> dict:
        return {
            "param_mean": self.param_mean.tolist(),
            "param_std": self.param_std.tolist(),
            "contour_mean": self.contour_mean.tolist(),
            "contour_std": self.contour_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Stats3D":
        return cls(
            param_mean=np.array(d["param_mean"], dtype=np.float32),
            param_std=np.array(d["param_std"], dtype=np.float32),
            contour_mean=np.array(d["contour_mean"], dtype=np.float32),
            contour_std=np.array(d["contour_std"], dtype=np.float32),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "Stats3D":
        return cls.from_dict(json.loads(Path(path).read_text()))


def fit_stats(params: np.ndarray, contours: np.ndarray) -> Stats3D:
    return Stats3D(
        param_mean=params.mean(axis=0).astype(np.float32),
        param_std=(params.std(axis=0) + _EPS).astype(np.float32),
        contour_mean=contours.mean(axis=0).astype(np.float32),
        contour_std=(contours.std(axis=0) + _EPS).astype(np.float32),
    )


def normalize_params(p: np.ndarray, stats: Stats3D) -> np.ndarray:
    return ((p - stats.param_mean) / stats.param_std).astype(np.float32)


def denormalize_params(p: np.ndarray, stats: Stats3D) -> np.ndarray:
    return (p * stats.param_std + stats.param_mean).astype(np.float32)


def normalize_contour(c: np.ndarray, stats: Stats3D) -> np.ndarray:
    return ((c - stats.contour_mean) / stats.contour_std).astype(np.float32)


def denormalize_contour(c: np.ndarray, stats: Stats3D) -> np.ndarray:
    return (c * stats.contour_std + stats.contour_mean).astype(np.float32)
