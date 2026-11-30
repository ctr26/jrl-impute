# Method — deconvolution with an imputed, spatially varying PSF

> Atomic note for `simulate_demo.py`. Covers what is simulated, how `H` is built, why imputation happens in **patch space**, and current results.

## Idea

- **Problem**: a microscope's PSF varies across the field. Measuring it everywhere is impractical; you get PSFs only at a few **beads**.
- **Approach**:
  - Treat the per-location PSF table as a matrix with missing rows.
  - **Impute** the missing rows (matrix completion, in the spirit of the Netflix prize).
  - Build the measurement matrix from the completed table.
  - Deconvolve with matrix Richardson–Lucy ([richardson_lucy.md](richardson_lucy.md)).

```mermaid
flowchart LR
    A[Test card<br/>astronaut ↓scale] --> B[PSF table P<br/>N_v × k²]
    B --> C[H = build_measurement_matrix]
    C -->|y = Hᵀx + noise| D[Noisy image]
    B --> E[Keep `beads` rows<br/>NaN the rest]
    E --> F[Impute<br/>mean / knn / iterative<br/>+ voxel coords]
    F --> G[H̃ from imputed P̃]
    D --> R1[RL with H]
    C --> R1
    D --> R2[RL with H̃]
    G --> R2
    R1 --> S[SSIM vs truth]
    R2 --> S
```

## Objects and conventions

| Symbol | Shape | Code | Meaning |
|---|---|---|---|
| `x` | `N_v` | `astro.ravel()` | Ground-truth object |
| `P` | `N_v × k²` | `patches` | Row *i* is the flattened `k×k` PSF at voxel *i* |
| `H` | `N_v × N_p` (sparse) | `build_measurement_matrix` | Row *i* is the image of a delta at voxel *i* blurred by `P[i]` |
| `y` | `N_p` | `astro_blur` / `astro_noisy` | Measured image, `y = Hᵀ x (+ noise)` |

- **Transpose convention.** Rows of `H` are per-voxel PSFs, which is the natural layout for imputation (one sample per row). The forward operator is therefore `A = Hᵀ`.
  - The original script passed `H` itself to RL. That is wrong for an asymmetric PSF. Even for the boxcar it wasn't exact at the borders: the old `H` used `ndimage.convolve` (reflect boundary), but the blur used zero-padded `conv2`.
  - `test_forward_model_matches_conv2_for_asymmetric_psf` checks that `Hᵀx == conv2(x, psf, 'same')` exactly.
- **Sparse `H`.** The old dense `H` at `scale=4` was 16384² float64, about **2 GB**. CSR storage costs `O(N_v · k²)`.
  - The entries are built directly from patch offsets (tap *m* of voxel *q* lands on pixel `q + m − (k−1)//2`, as in `conv2 'same'`). Build time is therefore also `O(N_v · k²)`: 0.01 s at 128², where the old per-voxel `conv2` loop took about 11 s.
  - Tests check this against `conv2` for PSF sizes 1–5 and for per-voxel patches.

## Spatially varying PSF (`--variable-psf`)

- **Model**: a normalised Gaussian whose width grows linearly with normalised radius `r ∈ [0, √2]`:
  - `σ(r) = σ_min + (σ_max − σ_min) · r/√2`, with defaults `σ_min = 0.6` px and `σ_max = 2.0` px, on a `7×7` patch.
- **Origin**: this follows `sigma_scale` / `psf_guass` in `simulate_demo_variable_psf.py`. The parameters are rescaled so the PSF stays inside the patch.

## Why impute in patch space, not pixel space

The original script set whole rows of the pixel-space `H` to NaN and ran `SimpleImputer` / `IterativeImputer` on `H`.

**Proposition.** Let `f` be any column-wise imputer whose output for a row depends only on that row's observed entries (and the fitted model). Then every row with **no** observed entries gets the **same** imputed vector `u`, whatever its voxel index *i*.

**Proof.** A fully missing row presents the identical input (all-NaN) to `f`, so it gets the identical output. ∎

**Consequences.**

- `SimpleImputer(mean)`:
  - `u_j = (1/m) Σ_{r ∈ beads} H[r, j]`, which is the average of the bead images.
  - So every un-measured voxel is modelled as emitting light at the **bead locations**, not around itself. The completed `H` is physically wrong.
- `IterativeImputer`:
  - It starts from that same `u` and regresses each column on other columns that are equally uninformative for those rows.
  - Every un-measured row stays identical.
- **Fix used here** (`nuke_and_impute`):
  1. Impute the PSF **patch** table `P`, where rows are directly comparable PSFs, centred.
  2. Append the voxel coordinates `(row, col)/max(shape)` as **always-observed** features. This breaks the symmetry above, so position-aware imputers can interpolate between beads.
  3. Project the imputed patches back onto PSFs: clip to `≥ 0`, renormalise to sum 1.
     - A row with nothing left after clipping falls back to the mean bead PSF.
     - `beads` must lie in `[1, N_v − 1]`.
- This matches the direction of the later work: `psf_window_volume` in `simulate_demo_variable_psf.py`, and bead cropping + PCA in `airy_get_psf.py`.

## Imputers

| `--imputer` | Model | Uses position? | Expected behaviour |
|---|---|---|---|
| `mean` | `SimpleImputer` | no | Mean PSF everywhere. Exact for an invariant PSF. |
| `knn` (default) | `KNNImputer(k=5, distance-weighted)` | yes (only observed features of nuked rows) | Inverse-distance blend of nearby beads |
| `iterative` | `IterativeImputer` (BayesianRidge, `min_value=0`) | yes, linearly | Close to `mean` (see below) |

### Why `iterative` ends up close to `mean`

1. **Uninformative predictors.** For a nuked row, every PSF-column predictor starts at its column mean. A ridge fit with an intercept predicts the target's mean at the predictor centroid, so the PSF columns contribute almost nothing.
2. **The coordinate terms can't help.** Only the two coordinate terms can move the prediction, and they enter *linearly*.
   - For the radial `σ(r)` used here, the best linear fit in `(row, col)` is ≈ 0 by symmetry.
   - PSF pixel values are also non-linear in `σ`.
3. **Even a linear width barely helps.** Making `σ` exactly linear in the column coordinate improved `iterative` only slightly: PSF RMSE 0.0139, against 0.0171 for `mean` and 0.0036 for `knn` (64×64, 100 beads).

## Results

Command: `python simulate_demo.py [--variable-psf] --imputer …`. Settings: 64×64 card, 100 beads (2.4 % of voxels), 30 RL iterations, `seed=0`.

| PSF | Imputer | SSIM noisy | SSIM RL (true `H`) | SSIM RL (imputed `H̃`) | PSF RMSE on imputed rows |
|---|---|---|---|---|---|
| boxcar 3×3 (invariant) | knn | 0.828 | 0.833 | 0.833 | 0.0000 |
| Gaussian 7×7 (variable) | mean | 0.747 | 0.838 | 0.818 | 0.0104 |
| Gaussian 7×7 (variable) | knn | 0.747 | 0.838 | **0.836** | 0.0026 |
| Gaussian 7×7 (variable) | iterative | 0.747 | 0.838 | 0.818 | 0.0104 |

**Reading.**

- **Invariant PSF**: imputation is trivially exact, so `H̃ = H`.
- **Variable PSF**:
  - Position-aware `knn` recovers about **94 %** of the SSIM gap between the mean-PSF baseline and the oracle `H`: (0.83642 − 0.81819) / (0.83764 − 0.81819).
  - `iterative` agrees with `mean` to 4 decimal places. Its PSF tables differ by ≤ 2.3e-5.
- *Caveats*:
  - These are single-seed numbers on a small image.
  - **Noise model mismatch.** The noise is `(Poisson(25) − 10)/255`. That is *additive and independent of the signal*, with a +0.059 DC offset, so it is not the Poisson noise RL assumes. RL runs with `β = 0`.
  - With the boxcar PSF this noise dominates the blur, so RL gains little over the noisy input.
  - Treat these results as a sanity check, not a benchmark.

## Open directions

- **Better spatial regressors**: polynomial features in `(row, col)`, Gaussian processes, or the RF / MLP / GP regressors explored in `airy_get_psf.py`.
- **Low-rank completion**: PCA of the patches, then interpolate the PC weights, as in `airy_get_psf.py`.
- **3D**: the real data are z-stacks (`airy_get_psf.py`, `psf_window = [60, 20, 20]`).
- **Multi-seed sweeps**: report mean ± sd over seeds and bead counts.
- **Signal-dependent noise**: simulate Poisson noise on the signal (`rng.poisson(photons · y) / photons`), or pass the offset to RL as `beta`.
