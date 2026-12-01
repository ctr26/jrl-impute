# jrl-impute

Richardson–Lucy deconvolution with a **spatially varying PSF** that is measured at only a few beads and **imputed** everywhere else.

- **Pipeline**:
  - Measure PSFs at sparse beads.
  - Complete the per-location PSF table.
  - Build the sparse measurement matrix `H`.
  - Deconvolve with matrix RL.
- **Scope**: **simulated data only**. The real-bead script `airy_get_psf.py` is kept for reference but is out of scope.
- **Status**:
  - `simulate_demo.py` and `sweep.py` run end-to-end on current libraries and are covered by tests.
  - The other scripts are exploratory cell scripts (see [Repo map](#repo-map)).

```mermaid
flowchart LR
    beads[PSFs at beads] --> impute[Impute PSF table<br/>+ voxel coords]
    impute --> H[Sparse H]
    img[Blurred, noisy image] --> rl[Matrix RL<br/>A = Hᵀ]
    H --> rl
    rl --> out[Deconvolved image]
```

## Quickstart

```bash
pip install -r requirements.txt
python simulate_demo.py                                  # invariant 3×3 boxcar PSF
python simulate_demo.py --variable-psf --imputer knn     # Gaussian PSF widening with radius
python simulate_demo.py --variable-psf --imputer rbf     # best imputer in the sweep
python simulate_demo.py --help                           # scale, beads, imputer, iterations, seed…
python simulate_demo.py --variable-psf --imputer gp --bead-photons 1e3 --denoise-beads  # noisy beads
python sweep.py --outdir docs/figures                    # 7 imputers × 5 bead counts × 5 seeds
python sweep_noise.py --outdir docs/figures              # 7 imputers × 5 photon levels × 2 settings × 5 seeds, ~6 min
python sweep.py --psf-field aberrated --outdir docs/figures/aberrated        # astigmatism + coma field
python sweep_noise.py --psf-field aberrated --outdir docs/figures/aberrated
python -m pytest                                         # 44 tests, ~15 s
```

- **Outputs** go to `output/`. It is git-ignored, apart from two legacy figures that were already committed (`H_fixed.png`, `H_nuked.png`); the demo doesn't overwrite them.
  - `simulate_demo.png`: truth, corrupted, RL with the true `H`, RL with the imputed `H`.
  - `psf_table.png`: the PSF table before nuking, after nuking, and after imputation.
- **Runtime**: about 4 s (boxcar) to 7 s (variable PSF) at the default 64×64.

## Results

**Sweep**: variable PSF, 64×64, 5 seeds, mean ± sd. Full tables and their interpretation are in [docs/method.md](docs/method.md#sweep-7-imputers--5-bead-counts--5-seeds).

![Imputer sweep](docs/figures/sweep.png)

All columns are at **100 beads**. ΔSSIM is SSIM minus the true-`H` SSIM of the same seed, given as mean ± sd with the number of runs that beat the oracle in brackets.

| imputer | PSF RMSE | ΔSSIM vs true `H` | time / imputation |
|---|---|---|---|
| mean | 0.0104 ± 0.0001 | −0.018 ± 0.003 (0/5) | 0.014 s |
| iterative | 0.0104 ± 0.0001 | −0.018 ± 0.003 (0/5) | 0.23 s |
| poly | 0.0059 ± 0.0001 | −0.014 ± 0.002 (0/5) | 0.011 s |
| knn | 0.0028 ± 0.0006 | −0.004 ± 0.002 (0/5) | 3.5 s |
| gp | 0.0011 ± 0.0002 | **+0.0013 ± 0.0003 (5/5)** | 0.72 s |
| pca_rbf | 0.0010 ± 0.0005 | −0.0002 ± 0.0001 (0/5) | 0.035 s |
| **rbf** | **0.0010 ± 0.0005** | −0.0002 ± 0.0001 (0/5) | 0.016 s |

- **`rbf`** (thin-plate spline over the field) gives the lowest PSF error at every bead count, and it's fast.
- **`gp`** gives the best image. At ≥ 50 beads it edges past RL with the true `H` in 20/20 paired runs (by about +0.001 SSIM); its PSF error is higher than `rbf`'s.
- **Image quality saturates** at about 50 beads (≈ 1.2 % of voxels): beyond that, `rbf` is within 0.0005 SSIM of the true `H` and `gp` slightly above it.
- **Poor imputers get *worse* with more beads**: a "patchwork" `H` of exact bead rows among wrong rows hurts RL. See the [method doc](docs/method.md#the-patchwork-effect).

### Noisy beads

Each bead PSF is measured with Poisson noise at a fixed photon budget (100 beads). Full tables and caveats: [docs/method.md](docs/method.md#noisy-bead-psfs).

![Noisy beads](docs/figures/noise.png)

- **Noise reverses the ranking.** Exact interpolation (`rbf`) fits the noise: it falls behind `pca_rbf` and `gp` (on SSIM) from 10⁴ photons per bead and is the worst imputer at 10².
- **`gp` is the most robust**: best SSIM at every noise level, still above the true-`H` oracle at 10⁴ photons (5/5), and −0.0005 SSIM at 10³ when it also refits the bead rows.
- **Refit the bead rows when beads are dim** (`--denoise-beads`): at 10² photons it takes `gp` from −0.025 to −0.007 ΔSSIM.
- *The GP needed a fix to get there*: with noisy beads the old GP collapsed to the mean patch. It now uses global target scaling and a length-scale floor of one voxel; the exact-bead sweep above was re-run with it.

### Aberrated PSF field

PSF shape, not just width, changes across the field: off-axis astigmatism, coma and field curvature from a pupil model, with the optical axis off the image centre (`--psf-field aberrated`, `psf_field.py`). Details: [docs/method.md](docs/method.md#aberrated-psf-field).

![Aberrated PSF field](docs/figures/aberrated/psf_field.png)

- **`gp` keeps its lead**: lowest PSF RMSE everywhere, best ΔSSIM at ≤ 10⁴ photons with refitted beads (−0.002 at 10² photons); `rbf` edges it by ≤ 0.0002 on near-exact beads.
- **But it no longer beats the true `H`** (ΔSSIM 0.0000 vs +0.001 on the radial field), so that bonus looks like a side-effect of mis-fitting the radial field.
- **`pca_rbf` ≠ `rbf` any more**: 5 PCs can't span shape changes. `poly` becomes second-best on dim beads (10²–10³ photons) because Seidel terms are polynomial in field position.
- *Caveat*: a smooth Seidel field suits a smooth GP prior; fields with local structure are untested.

## Docs

| Doc | Contents |
|---|---|
| [docs/method.md](docs/method.md) | Problem setup, `H` conventions (`A = Hᵀ`), why imputation happens in patch space (with proof), imputers, the `pca_rbf` ≈ `rbf` lemma, the patchwork effect, sweep results |
| [docs/richardson_lucy.md](docs/richardson_lucy.md) | RL update rule, flux conservation, proof that the old `Aᵀ1 + 1` normalisation halves the output, gist check |
| [docs/scratchpad.md](docs/scratchpad.md) | Log of requests and decisions |

## Repo map

| File | Role | Runs on current libs? |
|---|---|---|
| `simulate_demo.py` | Main demo: simulate → impute → deconvolve → score | ✅ tested |
| `sweep.py` | Imputer × bead-count × seed sweep → CSVs + figure | ✅ tested |
| `sweep_noise.py` | Imputer × bead photon count × seed sweep (noisy beads) → CSVs + figure | ✅ tested |
| `richardson_lucy.py` | Matrix RL solver (RestoreTools port) | ✅ tested |
| `docs/figures/` | Committed sweep outputs (`sweep*`, `noise*`: figure, tables, summary and raw CSVs) | — |
| `tests/test_core.py` | Forward model and `Hᵀ` convention, RL scale, imputation validity, smoke runs | ✅ |
| `simulate_demo_variable_psf.py`, `_simulate_demo_variable_psf.py` | Earlier variable-PSF explorations, NN regressors | ⚠️ need Keras 2.x (`keras.wrappers.scikit_learn`) |
| `nn_model.py` | Keras PSF models | ⚠️ needs Keras 2.x |
| `airy_get_psf.py` | Real data: bead PSF extraction, PCA, spatial regression. **Out of scope** (simulated data only) | ⚠️ needs `pandas`, `pims`, `dask`, `seaborn` and bead data (not in repo; hard-coded paths) |
| `notebooks/` | Presentation and exploration notebooks | ⚠️ legacy, not maintained |
| `dead_code.py` | Graveyard | — |

*The legacy scripts received only import-level fixes:*

- `scipy.matrix` → `numpy.matrix`
- `np.NaN` → `np.nan`
- `np.int` → `int`
- the removed `sklearn` `Imputer` import was dropped
- `loguniform` is now imported from `scipy.stats`
- `interp2d` → a linear/nearest shim with the same call shape. *Values differ*: it is linear inside the bead hull and nearest-bead outside, where `interp2d` extrapolated a spline.

*They still use dense `H` and have not been re-run.*
