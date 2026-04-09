"""Loss functions for VAE and WGAN-GP training."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class VAELossOutputs:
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
    """Encourages decoded contour and decoded params to agree on throat/eps."""
    # Denormalize
    p = p_hat_norm * param_std + param_mean
    c = c_hat_norm.squeeze(1) * contour_std + contour_mean  # (B, L)
    rt_c = c.min(dim=-1).values
    re_c = c[:, -1]
    eps_c = (re_c / rt_c.clamp_min(1e-6)).pow(2)

    rt_p = p[:, idx_throat_r].clamp_min(1e-6)
    eps_p = p[:, idx_eps].clamp_min(1e-6)

    loss_throat = F.mse_loss(rt_c, rt_p)
    loss_eps = F.mse_loss(torch.log1p(eps_c), torch.log1p(eps_p))
    return loss_throat + loss_eps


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
) -> VAELossOutputs:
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
    return VAELossOutputs(total=total, recon_c=recon_c, recon_p=recon_p, kl=kl, phys=phys)


def gradient_penalty(
    critic,
    real_p: torch.Tensor,
    real_c: torch.Tensor,
    fake_p: torch.Tensor,
    fake_c: torch.Tensor,
) -> torch.Tensor:
    bsz = real_p.size(0)
    device = real_p.device
    alpha_p = torch.rand(bsz, 1, device=device)
    alpha_c = alpha_p.view(bsz, 1, 1)
    interp_p = (alpha_p * real_p + (1 - alpha_p) * fake_p).requires_grad_(True)
    interp_c = (alpha_c * real_c + (1 - alpha_c) * fake_c).requires_grad_(True)
    score = critic(interp_p, interp_c)
    grads = torch.autograd.grad(
        outputs=score,
        inputs=[interp_p, interp_c],
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )
    gp = 0.0
    for g in grads:
        g = g.contiguous().view(bsz, -1)
        gp = gp + ((g.norm(2, dim=1) - 1.0) ** 2).mean()
    return gp
