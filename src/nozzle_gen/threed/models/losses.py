"""3D VAE losses."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class VAELoss3DOutputs:
    total: torch.Tensor
    recon_c: torch.Tensor
    recon_p: torch.Tensor
    kl: torch.Tensor
    phys: torch.Tensor


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))


def physics_consistency_loss(
    p_hat_norm: torch.Tensor,
    c_hat_norm: torch.Tensor,
    *,
    param_mean: torch.Tensor,
    param_std: torch.Tensor,
    contour_mean: torch.Tensor,
    contour_std: torch.Tensor,
    idx_throat_r: int,
    idx_eps: int,
) -> torch.Tensor:
    """Encourages decoded 3D contour and decoded params to agree on throat/eps.

    Uses the equivalent (area-based) radius along x.
    """
    p = p_hat_norm * param_std + param_mean
    c = c_hat_norm.squeeze(1) * contour_mean.unsqueeze(0).new_zeros(0)  # placeholder
    # Recompute properly:
    c = c_hat_norm.squeeze(1) * contour_std.unsqueeze(0) + contour_mean.unsqueeze(0)
    # c shape: (B, NTHETA, NX). Area along x:
    A = 0.5 * c.pow(2).sum(dim=1) * (2.0 * torch.pi / c.shape[1])  # (B, NX)
    eq_r = torch.sqrt(A.clamp_min(1e-8) / torch.pi)
    rt_c = eq_r.min(dim=-1).values
    re_c = eq_r[:, -1]
    eps_c = (re_c / rt_c.clamp_min(1e-6)).pow(2)

    rt_p = p[:, idx_throat_r].clamp_min(1e-6)
    eps_p = p[:, idx_eps].clamp_min(1e-6)
    return F.mse_loss(rt_c, rt_p) + F.mse_loss(torch.log1p(eps_c), torch.log1p(eps_p))


def vae_loss(
    out,
    p_target: torch.Tensor,
    c_target: torch.Tensor,
    *,
    beta: float,
    lambda_p: float,
    lambda_phys: float,
    stats_tensors: dict | None = None,
    idx_throat_r: int = 0,
    idx_eps: int = 1,
) -> VAELoss3DOutputs:
    recon_c = F.mse_loss(out.c_hat, c_target)
    recon_p = F.mse_loss(out.p_hat, p_target)
    kl = kl_divergence(out.mu, out.logvar)
    if lambda_phys > 0 and stats_tensors is not None:
        phys = physics_consistency_loss(
            out.p_hat,
            out.c_hat,
            param_mean=stats_tensors["param_mean"],
            param_std=stats_tensors["param_std"],
            contour_mean=stats_tensors["contour_mean"],
            contour_std=stats_tensors["contour_std"],
            idx_throat_r=idx_throat_r,
            idx_eps=idx_eps,
        )
    else:
        phys = torch.zeros((), device=recon_c.device)
    total = recon_c + lambda_p * recon_p + beta * kl + lambda_phys * phys
    return VAELoss3DOutputs(total=total, recon_c=recon_c, recon_p=recon_p, kl=kl, phys=phys)
