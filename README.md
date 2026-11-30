# jrl-impute

Richardson–Lucy deconvolution with a **spatially varying PSF** that is measured at only a few beads and **imputed** everywhere else.

- **Pipeline**:
  - Measure PSFs at sparse beads.
  - Complete the per-location PSF table.
  - Build the sparse measurement matrix `H`.
  - Deconvolve with matrix RL.
- **Status**:
  - `simulate_demo.py` runs end-to-end on current libraries and is covered by tests.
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
python simulate_demo.py --help                           # scale, beads, imputer, iterations, seed…
python -m pytest                                         # 17 tests, ~5 s
```

- **Outputs** go to `output/`. It is git-ignored, apart from two legacy figures that were already committed (`H_fixed.png`, `H_nuked.png`); the demo doesn't overwrite them.
  - `simulate_demo.png`: truth, corrupted, RL with the true `H`, RL with the imputed `H`.
  - `psf_table.png`: the PSF table before nuking, after nuking, and after imputation.
- **Runtime**: about 4 s (boxcar) to 7 s (variable PSF) at the default 64×64.

## Results (64×64, 100 beads, 30 RL iterations, seed 0)

| PSF | Imputer | SSIM RL (true `H`) | SSIM RL (imputed `H`) |
|---|---|---|---|
| boxcar (invariant) | knn | 0.833 | 0.833 |
| Gaussian (variable) | mean | 0.838 | 0.818 |
| Gaussian (variable) | **knn** | 0.838 | **0.836** |
| Gaussian (variable) | iterative | 0.838 | 0.818 |

The full table, with an explanation of why `iterative` equals `mean` here, is in [docs/method.md](docs/method.md#results).

## Docs

| Doc | Contents |
|---|---|
| [docs/method.md](docs/method.md) | Problem setup, `H` conventions (`A = Hᵀ`), why imputation happens in patch space (with proof), imputers, results |
| [docs/richardson_lucy.md](docs/richardson_lucy.md) | RL update rule, flux conservation, proof that the old `Aᵀ1 + 1` normalisation halves the output, gist check |
| [docs/scratchpad.md](docs/scratchpad.md) | Log of requests and decisions |

## Repo map

| File | Role | Runs on current libs? |
|---|---|---|
| `simulate_demo.py` | Main demo: simulate → impute → deconvolve → score | ✅ tested |
| `richardson_lucy.py` | Matrix RL solver (RestoreTools port) | ✅ tested |
| `tests/test_core.py` | Forward model and `Hᵀ` convention, RL scale, imputation validity, smoke runs | ✅ |
| `simulate_demo_variable_psf.py`, `_simulate_demo_variable_psf.py` | Earlier variable-PSF explorations, NN regressors | ⚠️ need Keras 2.x (`keras.wrappers.scikit_learn`) |
| `nn_model.py` | Keras PSF models | ⚠️ needs Keras 2.x |
| `airy_get_psf.py` | Real data: bead PSF extraction, PCA, spatial regression | ⚠️ needs `pandas`, `pims`, `dask`, `seaborn` and bead data (not in repo; hard-coded paths) |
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
