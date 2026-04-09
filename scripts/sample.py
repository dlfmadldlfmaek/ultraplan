"""Sample new nozzles from a trained VAE or GAN."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from nozzle_gen.data.normalize import (
    Stats,
    denormalize_contour,
    denormalize_params,
)
from nozzle_gen.models.gan import NozzleGenerator
from nozzle_gen.models.vae import NozzleVAE
from nozzle_gen.physics.checks import monotonize, validate
from nozzle_gen.viz.plot import plot_grid, plot_nozzle


def _load_vae(ckpt: dict) -> NozzleVAE:
    cfg = ckpt["config"]["model"]
    m = NozzleVAE(
        param_dim=int(cfg["param_dim"]),
        contour_len=int(cfg["contour_len"]),
        z_dim=int(cfg["z_dim"]),
    )
    m.load_state_dict(ckpt["model"])
    return m


def _load_gan_generator(ckpt: dict) -> NozzleGenerator:
    cfg = ckpt["config"]["model"]
    g = NozzleGenerator(
        z_dim=int(cfg["z_dim"]),
        param_dim=int(cfg["param_dim"]),
        contour_len=int(cfg["contour_len"]),
    )
    g.load_state_dict(ckpt["G"])
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-kind", choices=["vae", "gan"], default="vae")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--stats", type=str, default="data/stats.json")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", type=str, default="samples")
    ap.add_argument("--max-tries", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    if args.model_kind == "vae":
        model = _load_vae(ckpt).to(device).eval()
        z_dim = model.z_dim
        decode = lambda z: model.decode(z)  # noqa: E731
    else:
        model = _load_gan_generator(ckpt).to(device).eval()
        z_dim = model.z_dim
        decode = lambda z: model(z)  # noqa: E731

    stats = Stats.load(args.stats)
    out_dir = Path(args.out) / args.model_kind
    out_dir.mkdir(parents=True, exist_ok=True)

    accepted_p, accepted_c = [], []
    tries = 0
    with torch.no_grad():
        while len(accepted_p) < args.n and tries < args.max_tries:
            tries += 1
            need = args.n - len(accepted_p)
            z = torch.randn(need * 2, z_dim, device=device)
            p_hat, c_hat = decode(z)
            p_np = p_hat.cpu().numpy()
            c_np = c_hat.squeeze(1).cpu().numpy()
            p_real = denormalize_params(p_np, stats)
            c_real = denormalize_contour(c_np, stats)
            for i in range(len(c_real)):
                c_clean = monotonize(c_real[i])
                res = validate(p_real[i], c_clean)
                if res.ok:
                    accepted_p.append(p_real[i])
                    accepted_c.append(c_clean)
                    if len(accepted_p) >= args.n:
                        break

    logging.info("accepted %d/%d in %d tries", len(accepted_p), args.n, tries)

    for i, (p, c) in enumerate(zip(accepted_p, accepted_c)):
        np.savetxt(out_dir / f"sample_{i:03d}.csv", c, delimiter=",")
        plot_nozzle(c, p, out_dir / f"sample_{i:03d}.png", title=f"sample {i}")
    if accepted_c:
        plot_grid(
            np.stack(accepted_c, axis=0),
            np.stack(accepted_p, axis=0),
            out_dir / "grid.png",
        )


if __name__ == "__main__":
    main()
