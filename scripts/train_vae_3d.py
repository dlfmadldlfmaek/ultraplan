"""Entry point: train the 3D VAE."""
from __future__ import annotations

import argparse
import logging

from nozzle_gen.threed.training.trainer_vae import train_vae_3d
from nozzle_gen.training.utils import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/vae_3d.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    run_dir = train_vae_3d(cfg)
    logging.info("3D VAE training complete: %s", run_dir)


if __name__ == "__main__":
    main()
