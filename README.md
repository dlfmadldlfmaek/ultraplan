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

## Real engine reference data

`data/reference/real_nozzles.csv` contains curated open parameters for ~12
production engines (Merlin, RL-10, RS-25, J-2, F-1, Vulcain 2, Raptor,
Rutherford, NK-33, RD-180). The loader (`load_reference_nozzles`) reconstructs
contours via the Rao bell builder and the dataset config can mix them in:

```yaml
data:
  sources:
    - kind: npz
      path: data/synthetic.npz
      weight: 1.0
    - kind: reference
      path: data/reference/real_nozzles.csv
      augment: 128
      weight: 5.0   # upweight real data
```

## CFD analysis (quasi-1D isentropic)

`nozzle_gen.cfd.quasi1d.analyze_nozzle(contour, gamma, T_chamber, P_chamber, MW)`
returns a `NozzleAnalysis` with `expansion_ratio`, `exit_mach`, `Cf_vacuum`,
`Cf_sealevel`, `Isp_vacuum_s`, `Isp_sealevel_s` and more. Validated against
RL-10A-4-2 (computed 432s vs published 451s ≈ 4% — typical agreement for
inviscid, frozen-flow quasi-1D).

`scripts/sample_3d.py` runs the CFD on every accepted sample and writes a
`summary.json` plus annotated 3D plots labelled with `Isp_vac` and `Me`.

## 3D non-axisymmetric pipeline

A parallel subpackage `nozzle_gen.threed` adds:

- **Contour grid**: `(NTHETA, NX) = (16, 128)` field of `r(θ, x)`
- **Synthetic types**: axisymmetric (Rao broadcast), scarfed (tilted exit),
  lobed (k-fold cosine perturbation growing from throat to exit)
- **VAE**: 2D Conv encoder/decoder with **circular padding on the θ axis**
- **Physics**: throat / expansion ratio computed from cross-section area
  `A(x) = ½ ∫ r²(θ) dθ`; `monotonize` projects each θ slice
- **Viz**: 3D surface render via `mplot3d` + per-axial cross sections

```bash
python scripts/build_dataset_3d.py --n 20000 --out data/synthetic_3d.npz
python scripts/train_vae_3d.py --config configs/vae_3d.yaml
python scripts/sample_3d.py --ckpt runs/vae_3d/<ts>/ckpt_best.pt --n 12
```

Outputs go to `samples/vae_3d/` as `sample_XXX_3d.png` (3D render),
`sample_XXX_xs.png` (4 cross sections), `sample_XXX.npy` (raw `(16, 128)`
array), and `summary.json` (CFD metrics for every accepted sample).

## Out of scope

- Coupling with CFD / Isp simulators.
- Conditional generation (cVAE, cGAN). Easy to add by concatenating conditions
  to `z` and the critic.
- Multi-GPU (DDP). Hooks live in `nozzle_gen.training.utils` only.
- Aerospike and 3D non-axisymmetric nozzles.
