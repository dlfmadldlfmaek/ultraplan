"""Generate rotating GIFs and a latent-walk GIF from a trained 3D VAE."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from nozzle_gen.threed.data.normalize import (
    Stats3D,
    denormalize_contour,
    denormalize_params,
)
from nozzle_gen.threed.models.vae import NozzleVAE3D
from nozzle_gen.threed.physics.checks import monotonize, validate
from nozzle_gen.threed.viz.animate import latent_walk_gif, rotating_gif


def _load_vae(ckpt: dict) -> NozzleVAE3D:
    mc = ckpt["config"]["model"]
    m = NozzleVAE3D(
        param_dim=int(mc["param_dim"]),
        ntheta=int(mc["ntheta"]),
        nx=int(mc["nx"]),
        z_dim=int(mc["z_dim"]),
    )
    m.load_state_dict(ckpt["model"])
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--stats", type=str, default="data/stats_3d.json")
    ap.add_argument("--out", type=str, default="samples/vae_3d/anim")
    ap.add_argument("--rotating-n", type=int, default=3,
                    help="number of distinct samples to rotate")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--latent-walk", action="store_true",
                    help="also produce a latent-walk GIF between two random samples")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = _load_vae(ckpt).to(device).eval()
    stats = Stats3D.load(args.stats)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Rotating GIFs of N accepted samples
    rng = np.random.default_rng(0)
    accepted = []
    tries = 0
    with torch.no_grad():
        while len(accepted) < args.rotating_n and tries < 32:
            tries += 1
            z = torch.randn(args.rotating_n * 2, model.z_dim, device=device)
            p_hat, c_hat = model.decode(z)
            p_np = denormalize_params(p_hat.cpu().numpy(), stats)
            c_np = denormalize_contour(c_hat.squeeze(1).cpu().numpy(), stats)
            for i in range(len(c_np)):
                cm = monotonize(c_np[i])
                if validate(p_np[i], cm).ok:
                    accepted.append((p_np[i], cm, z[i].cpu().numpy()))
                    if len(accepted) >= args.rotating_n:
                        break
    logging.info("rotating: accepted %d/%d", len(accepted), args.rotating_n)

    for i, (p, c, _) in enumerate(accepted):
        path = out_dir / f"rotating_{i:02d}.gif"
        rotating_gif(c, p, path, frames=args.frames, fps=args.fps,
                     title=f"sample {i}")
        logging.info("wrote %s", path)

    # 2. Latent walk between two random valid samples
    if args.latent_walk and len(accepted) >= 2:
        z1 = accepted[0][2].astype(np.float32)
        z2 = accepted[1][2].astype(np.float32)
        path = out_dir / "latent_walk.gif"

        def decoder(z_t):
            return model.decode(z_t.to(device))

        def deparam(p_np):
            return denormalize_params(p_np, stats)

        def decont(c_np):
            return denormalize_contour(c_np, stats)

        latent_walk_gif(
            decoder_fn=decoder,
            z_start=z1,
            z_end=z2,
            denormalize_contour_fn=decont,
            denormalize_params_fn=deparam,
            out_path=path,
            frames=args.frames,
            fps=args.fps,
            monotonize_fn=monotonize,
        )
        logging.info("wrote %s", path)


if __name__ == "__main__":
    main()
