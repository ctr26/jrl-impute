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
python sweep.py --outdir docs/figures                    # 7 imputers × 5 bead counts × 5 seeds, ~2.5 min
python -m pytest                                         # 21 tests, ~6 s
```

- **Outputs** go to `output/`. It is git-ignored, apart from two legacy figures that were already committed (`H_fixed.png`, `H_nuked.png`); the demo doesn't overwrite them.
  - `simulate_demo.png`: truth, corrupted, RL with the true `H`, RL with the imputed `H`.
  - `psf_table.png`: the PSF table before nuking, after nuking, and after imputation.
- **Runtime**: about 4 s (boxcar) to 7 s (variable PSF) at the default 64×64.

## Results

**Sweep**: variable PSF, 64×64, 5 seeds, mean ± sd. Full tables and their interpretation are in [docs/method.md](docs/method.md#sweep-7-imputers--5-bead-counts--5-seeds).

![Imputer sweep](docs/figures/sweep.png)

| imputer | PSF RMSE @ 100 beads | SSIM @ 100 beads | time / imputation |
|---|---|---|---|
| mean ≈ iterative | 0.0104 ± 0.0001 | 0.817 ± 0.002 | 0.01 / 0.4 s |
| poly | 0.0059 ± 0.0001 | 0.821 ± 0.004 | 0.01 s |
| knn | 0.0028 ± 0.0006 | 0.831 ± 0.004 | 3.6 s |
| gp | 0.0012 ± 0.0003 | 0.836 ± 0.004 | 1.3 s |
| **rbf ≈ pca_rbf** | **0.0010 ± 0.0005** | 0.835 ± 0.003 | 0.03 s |
| *true `H` (oracle)* | 0 | 0.835 | — |

- **`rbf`** (thin-plate spline over the field) gives the lowest PSF error at every bead count, and it's fast.
- **Image quality saturates** at about 50 beads (≈ 1.2 % of voxels): beyond that, `rbf` and `gp` sit within 0.001 SSIM of RL with the true `H`.
- **Poor imputers get *worse* with more beads**: a "patchwork" `H` of exact bead rows among wrong rows hurts RL. See the [method doc](docs/method.md#the-patchwork-effect).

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
| `richardson_lucy.py` | Matrix RL solver (RestoreTools port) | ✅ tested |
| `docs/figures/` | Committed sweep outputs (`sweep.png`, `sweep_summary.csv`, `sweep_raw.csv`) | — |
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
