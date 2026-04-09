"""Interpolate between two real samples in the VAE latent space."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from nozzle_gen.data.dataset import NozzleDataset, build_or_load_stats
from nozzle_gen.data.normalize import denormalize_contour, denormalize_params
from nozzle_gen.models.vae import NozzleVAE
from nozzle_gen.training.utils import load_config
from nozzle_gen.viz.plot import plot_nozzle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--config", type=str, default="configs/vae.yaml")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=str, default="samples/interp")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    mc = ckpt["config"]["model"]
    model = NozzleVAE(
        param_dim=int(mc["param_dim"]),
        contour_len=int(mc["contour_len"]),
        z_dim=int(mc["z_dim"]),
    ).to(device).eval()
    model.load_state_dict(ckpt["model"])

    stats, _, _ = build_or_load_stats(cfg["data"]["sources"], cfg["data"]["stats"])
    ds = NozzleDataset(cfg["data"]["sources"], stats)
    rng = np.random.default_rng(0)
    i, j = rng.choice(len(ds), size=2, replace=False).tolist()
    p1, c1 = ds[i]
    p2, c2 = ds[j]
    p1 = p1.unsqueeze(0).to(device)
    c1 = c1.unsqueeze(0).to(device)
    p2 = p2.unsqueeze(0).to(device)
    c2 = c2.unsqueeze(0).to(device)
    with torch.no_grad():
        mu1, _ = model.encode(p1, c1)
        mu2, _ = model.encode(p2, c2)
        ts = torch.linspace(0.0, 1.0, args.n, device=device)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, t in enumerate(ts):
            z = (1 - t) * mu1 + t * mu2
            p_hat, c_hat = model.decode(z)
            p_np = denormalize_params(p_hat.cpu().numpy(), stats)[0]
            c_np = denormalize_contour(c_hat.squeeze(1).cpu().numpy(), stats)[0]
            plot_nozzle(c_np, p_np, out_dir / f"frame_{k:02d}.png", title=f"t={float(t):.2f}")
    logging.info("wrote %d frames to %s", args.n, out_dir)


if __name__ == "__main__":
    main()
