"""Variational autoencoder for joint (params, contour) representation."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


def _gelu_block(in_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.GELU())


class ParamEncoder(nn.Module):
    def __init__(self, param_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(param_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ContourEncoder(nn.Module):
    def __init__(self, contour_len: int = 128, out_dim: int = 64):
        super().__init__()
        self.contour_len = contour_len
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        # length after 3 stride-2 convs: ceil(L/8)
        flat = 128 * ((contour_len + 7) // 8)
        self.fc = nn.Linear(flat, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        h = self.conv(x)
        h = h.flatten(1)
        return self.fc(h)


class ContourDecoder(nn.Module):
    def __init__(self, z_dim: int, contour_len: int = 128):
        super().__init__()
        self.contour_len = contour_len
        self.start_len = (contour_len + 7) // 8
        self.fc = nn.Linear(z_dim, 128 * self.start_len)
        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 16),
            nn.GELU(),
            nn.Conv1d(16, 1, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 128, self.start_len)
        h = self.deconv(h)
        # Crop or pad to exactly contour_len
        if h.shape[-1] > self.contour_len:
            h = h[..., : self.contour_len]
        elif h.shape[-1] < self.contour_len:
            pad = self.contour_len - h.shape[-1]
            h = torch.nn.functional.pad(h, (0, pad))
        return h  # (B, 1, L)


class ParamDecoder(nn.Module):
    def __init__(self, z_dim: int, param_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, param_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


@dataclass
class VAEOutput:
    p_hat: torch.Tensor
    c_hat: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    z: torch.Tensor


class NozzleVAE(nn.Module):
    def __init__(self, param_dim: int = 12, contour_len: int = 128, z_dim: int = 16):
        super().__init__()
        self.z_dim = z_dim
        self.param_dim = param_dim
        self.contour_len = contour_len
        self.enc_p = ParamEncoder(param_dim, hidden=64)
        self.enc_c = ContourEncoder(contour_len, out_dim=64)
        self.fuse = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.to_mu = nn.Linear(128, z_dim)
        self.to_logvar = nn.Linear(128, z_dim)
        self.dec_p = ParamDecoder(z_dim, param_dim, hidden=64)
        self.dec_c = ContourDecoder(z_dim, contour_len)

    def encode(self, p: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hp = self.enc_p(p)
        hc = self.enc_c(c)
        h = self.fuse(torch.cat([hp, hc], dim=-1))
        return self.to_mu(h), self.to_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dec_p(z), self.dec_c(z)

    def forward(self, p: torch.Tensor, c: torch.Tensor) -> VAEOutput:
        mu, logvar = self.encode(p, c)
        z = self.reparameterize(mu, logvar)
        p_hat, c_hat = self.decode(z)
        return VAEOutput(p_hat=p_hat, c_hat=c_hat, mu=mu, logvar=logvar, z=z)
