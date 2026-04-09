"""Entry point: train the WGAN-GP."""
from __future__ import annotations

import argparse
import logging

from nozzle_gen.training.trainer_gan import train_gan
from nozzle_gen.training.utils import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/gan.yaml")
    ap.add_argument("--init-from", type=str, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.init_from:
        cfg.setdefault("train", {})["init_from"] = args.init_from
    run_dir = train_gan(cfg)
    logging.info("GAN training complete: %s", run_dir)


if __name__ == "__main__":
    main()
