"""Generate a synthetic 3D nozzle dataset and save as NPZ + stats.json."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from nozzle_gen.threed.data.normalize import fit_stats
from nozzle_gen.threed.data.synthetic import axisymmetric, lobed, scarfed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", type=str, default="data/synthetic_3d.npz")
    ap.add_argument("--stats", type=str, default="data/stats_3d.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rng = np.random.default_rng(args.seed)

    per_type = args.n // 3
    samplers = [axisymmetric.sample, scarfed.sample, lobed.sample]
    counts = [per_type, per_type, args.n - 2 * per_type]

    params_list, contours_list = [], []
    for fn, count in zip(samplers, counts):
        for _ in range(count):
            p, c = fn(rng)
            params_list.append(p)
            contours_list.append(c)

    params = np.stack(params_list, axis=0)
    contours = np.stack(contours_list, axis=0)
    perm = rng.permutation(len(params))
    params = params[perm]
    contours = contours[perm]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, params=params, contours=contours)
    logging.info("wrote %s with %d samples (contours %s)", out_path, len(params), contours.shape)

    stats = fit_stats(params, contours)
    stats.save(args.stats)
    logging.info("wrote stats to %s", args.stats)


if __name__ == "__main__":
    main()
