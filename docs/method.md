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
  - The original script passed `H` itself to RL. That is only correct for a symmetric PSF.
  - `test_forward_model_matches_conv2_for_asymmetric_psf` checks that `Hᵀx == conv2(x, psf, 'same')` exactly.
- **Sparse `H`.** The old dense `H` at `scale=4` was 16384² float64, about **2 GB**. CSR storage costs `O(N_v · k²)`.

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
- This matches the direction of the later work: `psf_window_volume` in `simulate_demo_variable_psf.py`, and bead cropping + PCA in `airy_get_psf.py`.

## Imputers

| `--imputer` | Model | Uses position? | Expected behaviour |
|---|---|---|---|
| `mean` | `SimpleImputer` | no | Mean PSF everywhere. Exact for an invariant PSF. |
| `knn` (default) | `KNNImputer(k=5, distance-weighted)` | yes (only observed features of nuked rows) | Inverse-distance blend of nearby beads |
| `iterative` | `IterativeImputer` (BayesianRidge) | yes, linearly | Linear in `(row, col)`, so it can't represent a radial `σ(r)` and falls back to roughly the mean |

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
  - Position-aware `knn` recovers about 92 % of the SSIM gap between the mean-PSF baseline and the oracle `H`: (0.836 − 0.818) / (0.838 − 0.818).
  - `iterative` matches `mean` exactly, as predicted.
- *Caveats*:
  - These are single-seed numbers on a small image.
  - With the boxcar PSF, Poisson noise dominates the blur, so RL gains little over the noisy input.
  - Treat these results as a sanity check, not a benchmark.

## Open directions

- **Better spatial regressors**: polynomial features in `(row, col)`, Gaussian processes, or the RF / MLP / GP regressors explored in `airy_get_psf.py`.
- **Low-rank completion**: PCA of the patches, then interpolate the PC weights, as in `airy_get_psf.py`.
- **3D**: the real data are z-stacks (`airy_get_psf.py`, `psf_window = [60, 20, 20]`).
- **Multi-seed sweeps**: report mean ± sd over seeds and bead counts.
