"""WGAN-GP training loop."""
from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from nozzle_gen.data.dataset import NozzleDataset, build_or_load_stats
from nozzle_gen.models.gan import NozzleCritic, NozzleGenerator
from nozzle_gen.models.losses import gradient_penalty

from .utils import (
    EpochMeter,
    make_run_dir,
    save_checkpoint,
    select_device,
    set_seed,
)


def train_gan(cfg: dict) -> Path:
    set_seed(int(cfg["train"].get("seed", 42)))
    device = select_device(cfg["train"].get("device", "cuda"))
    logging.info("Training GAN on device=%s", device)

    sources = cfg["data"]["sources"]
    stats_path = cfg["data"]["stats"]
    stats, _, _ = build_or_load_stats(sources, stats_path)
    full = NozzleDataset(sources, stats)

    bs = int(cfg["data"]["batch_size"])
    nw = int(cfg["data"].get("num_workers", 0))
    loader = DataLoader(full, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True)

    z_dim = int(cfg["model"]["z_dim"])
    G = NozzleGenerator(
        z_dim=z_dim,
        param_dim=int(cfg["model"]["param_dim"]),
        contour_len=int(cfg["model"]["contour_len"]),
    ).to(device)
    D = NozzleCritic(
        param_dim=int(cfg["model"]["param_dim"]),
        contour_len=int(cfg["model"]["contour_len"]),
    ).to(device)

    init_from = cfg["train"].get("init_from")
    if init_from:
        ckpt = torch.load(init_from, map_location=device)
        loaded = G.init_from_vae(ckpt["model"])
        logging.info("init G from VAE: loaded %s tensors", loaded)

    lr = float(cfg["train"]["lr"])
    betas = tuple(cfg["train"].get("betas", (0.0, 0.9)))
    opt_g = torch.optim.AdamW(G.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.AdamW(D.parameters(), lr=lr, betas=betas)

    lambda_gp = float(cfg["loss"]["lambda_gp"])
    critic_iters = int(cfg["loss"]["critic_iters"])
    epochs = int(cfg["train"]["epochs"])

    run_dir = make_run_dir(cfg["train"]["out_dir"])
    writer = SummaryWriter(log_dir=str(run_dir))
    log_every = int(cfg["train"].get("log_every", 50))
    global_step = 0

    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    # WGAN-GP needs second-order gradients; AMP can be unstable for GP. Disable autocast for D step.
    scaler_g = torch.cuda.amp.GradScaler(enabled=use_amp)

    for epoch in range(epochs):
        d_meter = EpochMeter("d")
        g_meter = EpochMeter("g")
        critic_step = 0
        data_iter = iter(loader)
        while True:
            # Critic updates
            for _ in range(critic_iters):
                try:
                    real_p, real_c = next(data_iter)
                except StopIteration:
                    data_iter = None
                    break
                real_p = real_p.to(device)
                real_c = real_c.to(device)
                z = torch.randn(real_p.size(0), z_dim, device=device)
                with torch.no_grad():
                    fake_p, fake_c = G(z)
                opt_d.zero_grad(set_to_none=True)
                d_real = D(real_p, real_c).mean()
                d_fake = D(fake_p, fake_c).mean()
                gp = gradient_penalty(D, real_p, real_c, fake_p, fake_c)
                d_loss = d_fake - d_real + lambda_gp * gp
                d_loss.backward()
                opt_d.step()
                d_meter.update(d_loss.item(), real_p.size(0))
                critic_step += 1
            if data_iter is None:
                break

            # Generator update
            z = torch.randn(bs, z_dim, device=device)
            opt_g.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                fake_p, fake_c = G(z)
                g_loss = -D(fake_p, fake_c).mean()
            scaler_g.scale(g_loss).backward()
            scaler_g.step(opt_g)
            scaler_g.update()
            g_meter.update(g_loss.item(), bs)

            if global_step % log_every == 0:
                writer.add_scalar("train/d_loss", d_loss.item(), global_step)
                writer.add_scalar("train/g_loss", g_loss.item(), global_step)
                writer.add_scalar("train/gp", gp.item(), global_step)
            global_step += 1

        logging.info("epoch=%d d=%.4f g=%.4f", epoch, d_meter.avg, g_meter.avg)
        save_checkpoint(
            run_dir / "ckpt_last.pt",
            {
                "G": G.state_dict(),
                "D": D.state_dict(),
                "config": cfg,
                "epoch": epoch,
            },
        )

    writer.close()
    return run_dir
