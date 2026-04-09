"""Entry point: train the VAE."""
from __future__ import annotations

import argparse
import logging

from nozzle_gen.training.trainer_vae import train_vae
from nozzle_gen.training.utils import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/vae.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    run_dir = train_vae(cfg)
    logging.info("VAE training complete: %s", run_dir)


if __name__ == "__main__":
    main()
