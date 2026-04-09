# Rocket Nozzle Generative Design

Generative deep learning for rocket nozzle / engine contour design. The repository
provides a two-stage pipeline:

1. **VAE** (`nozzle_gen.models.vae.NozzleVAE`) — joint encoder over a 12-dimensional
   parameter vector and a length-128 axisymmetric contour `r(x)`. Trains a stable,
   interpretable latent space for nozzle shapes.
2. **WGAN-GP** (`nozzle_gen.models.gan.NozzleGenerator/NozzleCritic`) — refines
   sample quality, optionally initialized from the VAE decoder weights.

A synthetic data generator covers conical, Rao bell (80% TOP), and TIC-like
shapes. Real datasets can be ingested through `nozzle_gen.data.loaders` (NPZ or
CSV) and mixed with the synthetic source.

## Quickstart

```bash
pip install -e .
pip install -r requirements.txt

# 1. Build a 20k-sample synthetic dataset + normalization stats
python scripts/build_dataset.py --n 20000 --out data/synthetic.npz

# 2. Train the VAE on GPU (falls back to CPU with a warning)
python scripts/train_vae.py --config configs/vae.yaml

# 3. Sample new nozzles, with physics validation re-rolling failures
python scripts/sample.py --model-kind vae \
    --ckpt runs/vae/<timestamp>/ckpt_best.pt --n 16

# 4. Latent-space interpolation between two real samples
python scripts/interpolate.py --ckpt runs/vae/<timestamp>/ckpt_best.pt --n 8

# 5. Optionally train the WGAN-GP, warm-started from the VAE decoder
python scripts/train_gan.py --config configs/gan.yaml \
    --init-from runs/vae/<timestamp>/ckpt_best.pt
python scripts/sample.py --model-kind gan \
    --ckpt runs/gan/<timestamp>/ckpt_last.pt --n 16
```

Outputs are written to `samples/<model-kind>/` as `sample_XXX.{csv,png}` plus a
`grid.png` overview. TensorBoard logs go to `runs/{vae,gan}/<timestamp>/`.

## Data format

Each sample consists of:

- `params` ∈ ℝ¹² — `[throat_radius, expansion_ratio, chamber_radius,
  chamber_length, convergence_angle_deg, initial_divergence_angle_deg,
  exit_angle_deg, nozzle_length, type_conical, type_rao, type_tic, reserved]`
- `contour` ∈ ℝ¹²⁸ — radius `r(x)` sampled at 128 normalized axial positions
  (chamber → convergent → throat → divergent).

To bring your own data, save an NPZ with arrays `contours` (and optionally
`params`) and reference it in `configs/vae.yaml` under `data.sources`. Missing
parameter vectors are auto-inferred via
`nozzle_gen.physics.checks.infer_params_from_contour`.

## Tests

```bash
pytest tests/
```

Covers the synthetic generators (shape, monotonicity, expansion ratio),
normalization round-trip, dataset assembly, VAE/GAN forward + backward shapes,
gradient penalty, and the physics validator on good/bad inputs.

## Out of scope

- Coupling with CFD / Isp simulators.
- Conditional generation (cVAE, cGAN). Easy to add by concatenating conditions
  to `z` and the critic.
- Multi-GPU (DDP). Hooks live in `nozzle_gen.training.utils` only.
- Aerospike and 3D non-axisymmetric nozzles.
