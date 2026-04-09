import torch

from nozzle_gen.models.gan import NozzleCritic, NozzleGenerator
from nozzle_gen.models.losses import gradient_penalty, vae_loss
from nozzle_gen.models.vae import NozzleVAE


def test_vae_forward_shapes():
    m = NozzleVAE(param_dim=12, contour_len=128, z_dim=16)
    p = torch.randn(8, 12)
    c = torch.randn(8, 1, 128)
    out = m(p, c)
    assert out.p_hat.shape == (8, 12)
    assert out.c_hat.shape == (8, 1, 128)
    assert out.mu.shape == (8, 16)
    losses = vae_loss(out, p, c, beta=0.5, lambda_p=1.0, lambda_phys=0.0)
    assert torch.isfinite(losses.total)
    losses.total.backward()


def test_gan_forward_and_gp():
    G = NozzleGenerator(z_dim=32, param_dim=12, contour_len=128)
    D = NozzleCritic(param_dim=12, contour_len=128)
    z = torch.randn(4, 32)
    fp, fc = G(z)
    assert fp.shape == (4, 12)
    assert fc.shape == (4, 1, 128)
    rp = torch.randn(4, 12)
    rc = torch.randn(4, 1, 128)
    score = D(rp, rc)
    assert score.shape == (4, 1)
    gp = gradient_penalty(D, rp, rc, fp.detach(), fc.detach())
    assert torch.isfinite(gp)


def test_gan_init_from_vae():
    vae = NozzleVAE(param_dim=12, contour_len=128, z_dim=16)
    G = NozzleGenerator(z_dim=16, param_dim=12, contour_len=128)
    loaded = G.init_from_vae(vae.state_dict())
    assert loaded > 0
