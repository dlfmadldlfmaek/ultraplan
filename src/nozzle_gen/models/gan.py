"""WGAN-GP for nozzle generation, reusing VAE building blocks."""
from __future__ import annotations

import torch
import torch.nn as nn

from .vae import ContourDecoder, ContourEncoder, ParamDecoder, ParamEncoder


class NozzleGenerator(nn.Module):
    def __init__(self, z_dim: int = 64, param_dim: int = 12, contour_len: int = 128):
        super().__init__()
        self.z_dim = z_dim
        self.dec_p = ParamDecoder(z_dim, param_dim, hidden=128)
        self.dec_c = ContourDecoder(z_dim, contour_len)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dec_p(z), self.dec_c(z)

    def init_from_vae(self, vae_state_dict: dict) -> None:
        """Best-effort initialization from a trained VAE checkpoint.

        Only loads matching shapes; ignores the rest.
        """
        own = self.state_dict()
        loaded = 0
        for k, v in vae_state_dict.items():
            if k.startswith("dec_p.") or k.startswith("dec_c."):
                if k in own and own[k].shape == v.shape:
                    own[k] = v
                    loaded += 1
        self.load_state_dict(own)
        return loaded


class NozzleCritic(nn.Module):
    def __init__(self, param_dim: int = 12, contour_len: int = 128, hidden: int = 128):
        super().__init__()
        self.enc_p = ParamEncoder(param_dim, hidden=hidden)
        self.enc_c = ContourEncoder(contour_len, out_dim=hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        hp = self.enc_p(p)
        hc = self.enc_c(c)
        h = torch.cat([hp, hc], dim=-1)
        return self.head(h)
