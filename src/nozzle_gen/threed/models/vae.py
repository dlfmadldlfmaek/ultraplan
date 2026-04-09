"""3D nozzle VAE: 2D conv encoder/decoder with circular padding on theta axis.

Convolutions stride only on the x axis (theta resolution stays at NTHETA=16
to avoid wrapping artifacts; instead theta capacity is increased via channels).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nozzle_gen.threed import NTHETA, NX


def _conv2d_circular(in_ch: int, out_ch: int, k=(3, 5), stride=(1, 2),
                     padding=(1, 2)) -> nn.Module:
    return nn.Conv2d(
        in_ch, out_ch, kernel_size=k, stride=stride, padding=padding,
        padding_mode="circular",
    )


class ParamEncoder(nn.Module):
    def __init__(self, param_dim: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(param_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ContourEncoder3D(nn.Module):
    def __init__(self, ntheta: int = NTHETA, nx: int = NX, out_dim: int = 96):
        super().__init__()
        self.ntheta = ntheta
        self.nx = nx
        self.conv = nn.Sequential(
            _conv2d_circular(1, 32),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            _conv2d_circular(32, 64),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            _conv2d_circular(64, 128),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        # 3 stride-2 on x axis: nx → nx/2 → nx/4 → nx/8
        x_out = max(1, nx // 8)
        self.fc = nn.Linear(128 * ntheta * x_out, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = h.flatten(1)
        return self.fc(h)


class ContourDecoder3D(nn.Module):
    def __init__(self, z_dim: int, ntheta: int = NTHETA, nx: int = NX):
        super().__init__()
        self.ntheta = ntheta
        self.nx = nx
        self.start_x = max(1, nx // 8)
        self.fc = nn.Linear(z_dim, 128 * ntheta * self.start_x)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=(1, 2), mode="nearest"),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, padding_mode="circular"),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Upsample(scale_factor=(1, 2), mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, padding_mode="circular"),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Upsample(scale_factor=(1, 2), mode="nearest"),
            nn.Conv2d(32, 16, kernel_size=3, padding=1, padding_mode="circular"),
            nn.GroupNorm(8, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="circular"),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 128, self.ntheta, self.start_x)
        h = self.up(h)
        # crop/pad x to exactly nx
        if h.shape[-1] > self.nx:
            h = h[..., : self.nx]
        elif h.shape[-1] < self.nx:
            h = F.pad(h, (0, self.nx - h.shape[-1]))
        return h  # (B, 1, NTHETA, NX)


class ParamDecoder(nn.Module):
    def __init__(self, z_dim: int, param_dim: int, hidden: int = 96):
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
class VAE3DOutput:
    p_hat: torch.Tensor
    c_hat: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    z: torch.Tensor


class NozzleVAE3D(nn.Module):
    def __init__(self, param_dim: int = 15, ntheta: int = NTHETA, nx: int = NX, z_dim: int = 32):
        super().__init__()
        self.z_dim = z_dim
        self.param_dim = param_dim
        self.ntheta = ntheta
        self.nx = nx
        self.enc_p = ParamEncoder(param_dim, hidden=96)
        self.enc_c = ContourEncoder3D(ntheta, nx, out_dim=96)
        self.fuse = nn.Sequential(
            nn.Linear(96 * 2, 192),
            nn.GELU(),
        )
        self.to_mu = nn.Linear(192, z_dim)
        self.to_logvar = nn.Linear(192, z_dim)
        self.dec_p = ParamDecoder(z_dim, param_dim, hidden=96)
        self.dec_c = ContourDecoder3D(z_dim, ntheta, nx)

    def encode(self, p: torch.Tensor, c: torch.Tensor):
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

    def forward(self, p: torch.Tensor, c: torch.Tensor) -> VAE3DOutput:
        mu, logvar = self.encode(p, c)
        z = self.reparameterize(mu, logvar)
        p_hat, c_hat = self.decode(z)
        return VAE3DOutput(p_hat=p_hat, c_hat=c_hat, mu=mu, logvar=logvar, z=z)
