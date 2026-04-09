"""Sample new 3D nozzles from a trained VAE; run quasi-1D CFD on each."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from nozzle_gen.cfd.quasi1d import analyze_nozzle
from nozzle_gen.threed.data.normalize import (
    Stats3D,
    denormalize_contour,
    denormalize_params,
)
from nozzle_gen.threed.models.vae import NozzleVAE3D
from nozzle_gen.threed.physics.checks import monotonize, validate
from nozzle_gen.threed.viz.plot import plot_cross_sections, plot_nozzle_3d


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
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", type=str, default="samples/vae_3d")
    ap.add_argument("--max-tries", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--gamma", type=float, default=1.2)
    ap.add_argument("--T-chamber", type=float, default=3500.0)
    ap.add_argument("--P-chamber", type=float, default=10e6)
    ap.add_argument("--MW", type=float, default=22.0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = _load_vae(ckpt).to(device).eval()
    stats = Stats3D.load(args.stats)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    accepted_p, accepted_c, accepted_cfd = [], [], []
    tries = 0
    with torch.no_grad():
        while len(accepted_p) < args.n and tries < args.max_tries:
            tries += 1
            need = args.n - len(accepted_p)
            z = torch.randn(need * 2, model.z_dim, device=device)
            p_hat, c_hat = model.decode(z)
            p_np = p_hat.cpu().numpy()
            c_np = c_hat.squeeze(1).cpu().numpy()
            p_real = denormalize_params(p_np, stats)
            c_real = denormalize_contour(c_np, stats)
            for i in range(len(c_real)):
                c_clean = monotonize(c_real[i])
                res = validate(p_real[i], c_clean)
                if res.ok:
                    cfd = analyze_nozzle(
                        c_clean,
                        gamma=args.gamma,
                        T_chamber=args.T_chamber,
                        P_chamber=args.P_chamber,
                        MW=args.MW,
                    )
                    accepted_p.append(p_real[i])
                    accepted_c.append(c_clean)
                    accepted_cfd.append(cfd.to_dict())
                    if len(accepted_p) >= args.n:
                        break

    logging.info("accepted %d/%d in %d tries", len(accepted_p), args.n, tries)

    summary = []
    for i, (p, c, cfd) in enumerate(zip(accepted_p, accepted_c, accepted_cfd)):
        np.save(out_dir / f"sample_{i:03d}.npy", c)
        title = f"sample {i} | Isp_vac={cfd['Isp_vacuum_s']:.0f}s | Me={cfd['exit_mach']:.2f}"
        plot_nozzle_3d(c, p, out_dir / f"sample_{i:03d}_3d.png", title=title)
        plot_cross_sections(c, out_dir / f"sample_{i:03d}_xs.png")
        summary.append({"index": i, "params": p.tolist(), "cfd": cfd})

    if accepted_p:
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        isps = [s["cfd"]["Isp_vacuum_s"] for s in summary]
        logging.info(
            "Isp_vacuum stats: min=%.1fs mean=%.1fs max=%.1fs",
            float(np.min(isps)), float(np.mean(isps)), float(np.max(isps)),
        )


if __name__ == "__main__":
    main()
