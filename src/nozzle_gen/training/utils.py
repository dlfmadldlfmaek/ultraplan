"""Training utilities: seed, device, logging, checkpoints, config loading."""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "cuda") -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda":
        logging.warning("CUDA requested but not available; falling back to CPU")
    return torch.device("cpu")


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_run_dir(out_dir: str | Path) -> Path:
    ts = time.strftime("%Y%m%d-%H%M%S")
    p = Path(out_dir) / ts
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_checkpoint(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def stats_to_tensors(stats, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "param_mean": torch.from_numpy(stats.param_mean).to(device),
        "param_std": torch.from_numpy(stats.param_std).to(device),
        "contour_mean": torch.from_numpy(stats.contour_mean).to(device),
        "contour_std": torch.from_numpy(stats.contour_std).to(device),
    }


@dataclass
class EpochMeter:
    name: str
    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)
