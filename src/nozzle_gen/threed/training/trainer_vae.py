"""3D VAE training loop (mirrors the 1D trainer)."""
from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

from nozzle_gen.threed.data.dataset import NozzleDataset3D, build_or_load_stats
from nozzle_gen.threed.models.losses import vae_loss
from nozzle_gen.threed.models.vae import NozzleVAE3D
from nozzle_gen.training.utils import (
    EpochMeter,
    make_run_dir,
    save_checkpoint,
    select_device,
    set_seed,
)


def _stats_to_tensors(stats, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "param_mean": torch.from_numpy(stats.param_mean).to(device),
        "param_std": torch.from_numpy(stats.param_std).to(device),
        "contour_mean": torch.from_numpy(stats.contour_mean).to(device),
        "contour_std": torch.from_numpy(stats.contour_std).to(device),
    }


def train_vae_3d(cfg: dict) -> Path:
    set_seed(int(cfg["train"].get("seed", 42)))
    device = select_device(cfg["train"].get("device", "cuda"))
    logging.info("Training 3D VAE on device=%s", device)

    sources = cfg["data"]["sources"]
    stats_path = cfg["data"]["stats"]
    stats, _, _ = build_or_load_stats(sources, stats_path)
    full = NozzleDataset3D(sources, stats)

    val_split = float(cfg["data"].get("val_split", 0.1))
    n_val = max(1, int(len(full) * val_split))
    n_train = len(full) - n_val
    train_ds, val_ds = random_split(
        full, [n_train, n_val], generator=torch.Generator().manual_seed(0)
    )

    bs = int(cfg["data"]["batch_size"])
    nw = int(cfg["data"].get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    model = NozzleVAE3D(
        param_dim=int(cfg["model"]["param_dim"]),
        ntheta=int(cfg["model"]["ntheta"]),
        nx=int(cfg["model"]["nx"]),
        z_dim=int(cfg["model"]["z_dim"]),
    ).to(device)

    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    wd = float(cfg["train"]["weight_decay"])
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    run_dir = make_run_dir(cfg["train"]["out_dir"])
    writer = SummaryWriter(log_dir=str(run_dir))

    lambda_p = float(cfg["loss"]["lambda_p"])
    lambda_phys = float(cfg["loss"]["lambda_phys"])
    beta_max = float(cfg["loss"].get("beta_max", 1.0))
    beta_warmup = int(cfg["loss"].get("beta_warmup_epochs", 5))
    stats_t = _stats_to_tensors(stats, device)

    log_every = int(cfg["train"].get("log_every", 50))
    best_val = float("inf")
    global_step = 0

    for epoch in range(epochs):
        model.train()
        beta = beta_max * min(1.0, (epoch + 1) / max(1, beta_warmup))
        meters = {k: EpochMeter(k) for k in ("total", "recon_c", "recon_p", "kl", "phys")}
        for p, c in train_loader:
            p = p.to(device, non_blocking=True)
            c = c.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(p, c)
                losses = vae_loss(
                    out, p, c,
                    beta=beta, lambda_p=lambda_p, lambda_phys=lambda_phys,
                    stats_tensors=stats_t,
                )
            scaler.scale(losses.total).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optim)
            scaler.update()

            bsz = p.size(0)
            for k, v in (("total", losses.total), ("recon_c", losses.recon_c),
                         ("recon_p", losses.recon_p), ("kl", losses.kl), ("phys", losses.phys)):
                meters[k].update(v.item(), bsz)

            if global_step % log_every == 0:
                writer.add_scalar("train/total", losses.total.item(), global_step)
                writer.add_scalar("train/recon_c", losses.recon_c.item(), global_step)
                writer.add_scalar("train/kl", losses.kl.item(), global_step)
                writer.add_scalar("train/phys", losses.phys.item(), global_step)
                writer.add_scalar("train/beta", beta, global_step)
            global_step += 1
        sched.step()

        model.eval()
        val_meter = EpochMeter("val")
        with torch.no_grad():
            for p, c in val_loader:
                p = p.to(device); c = c.to(device)
                out = model(p, c)
                losses = vae_loss(out, p, c, beta=beta, lambda_p=lambda_p, lambda_phys=0.0)
                val_meter.update(losses.recon_c.item() + losses.recon_p.item(), p.size(0))
        writer.add_scalar("val/recon", val_meter.avg, epoch)
        logging.info(
            "epoch=%d train_total=%.4f val_recon=%.4f kl=%.4f",
            epoch, meters["total"].avg, val_meter.avg, meters["kl"].avg,
        )

        if val_meter.avg < best_val:
            best_val = val_meter.avg
            save_checkpoint(
                run_dir / "ckpt_best.pt",
                {"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_recon": best_val},
            )
        save_checkpoint(
            run_dir / "ckpt_last.pt",
            {"model": model.state_dict(), "config": cfg, "epoch": epoch},
        )

    writer.close()
    return run_dir
