# Method — deconvolution with an imputed, spatially varying PSF

> Atomic note for `simulate_demo.py` and `sweep.py`. Covers what is simulated, how `H` is built, why imputation happens in **patch space**, the imputers, and results.
>
> **Scope: simulated data only.** The bead/real-data scripts (`airy_get_psf.py`) are out of scope.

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

Every nuked row has only its coordinates observed. So, apart from the sklearn imputers, imputation is **regression from `(row, col)` to the PSF patch**, fitted on the bead rows. The `CoordRegressor` adaptor does exactly that.

| `--imputer` | Model | Uses position? | Notes |
|---|---|---|---|
| `mean` | `SimpleImputer` | no | Mean bead PSF everywhere. Exact for an invariant PSF. |
| `knn` (demo default) | `KNNImputer(k=5, distance-weighted)` | yes | Inverse-distance blend of the 5 nearest beads |
| `iterative` | `IterativeImputer` (BayesianRidge, `min_value=0`) | yes, linearly | ≈ `mean` (see below) |
| `poly` | cubic `PolynomialFeatures` + `Ridge(α=1e-3)` | yes | Smooth global fit; can't follow the cone-shaped `σ ∝ r` at the centre |
| `rbf` | `scipy.interpolate.RBFInterpolator`, thin-plate spline | yes | Exact at beads, smooth in between |
| `pca_rbf` | PCA (5 PCs) of bead patches, then RBF on the PC scores | yes | The `airy_get_psf.py` idea. ≈ `rbf` (Lemma below) |
| `gp` | `GaussianProcessRegressor`, `C·RBF(ℓ ∈ [0.05, 5]) + White` | yes | ℓ is in field widths. *Unbounded, ℓ collapsed to about 1e-5 and the GP predicted the mean.* |

After imputing, every method's patches are projected back onto valid PSFs: clipped to `≥ 0`, renormalised to sum 1, with a mean-bead-PSF fallback for rows that sum to zero.

### Why `iterative` ends up close to `mean`

1. **Uninformative predictors.** For a nuked row, every PSF-column predictor starts at its column mean. A ridge fit with an intercept predicts the target's mean at the predictor centroid, so the PSF columns contribute almost nothing.
2. **The coordinate terms can't help.** Only the two coordinate terms can move the prediction, and they enter *linearly*.
   - For the radial `σ(r)` used here, the best linear fit in `(row, col)` is ≈ 0 by symmetry.
   - PSF pixel values are also non-linear in `σ`.
3. **Even a linear width barely helps.** Making `σ` exactly linear in the column coordinate improved `iterative` only slightly: PSF RMSE 0.0139, against 0.0171 for `mean` and 0.0036 for `knn` (64×64, 100 beads).

### Lemma — `pca_rbf` is `rbf` projected onto the PCA subspace

**Claim.**

- Let `R[·]` be RBF interpolation from the bead coordinates. It is linear in the data, and it reproduces constants: the thin-plate spline carries a degree-1 polynomial term.
- Let PCA have mean `μ` and orthonormal components `V` (so `VᵀV = I`).

Then `pca_rbf(q) = μ + (R[P](q) − μ) V Vᵀ`.

**Proof.**

1. The PC scores are `S = (P − 1μᵀ) V`.
2. By linearity, `R[S] = R[P − 1μᵀ] V`.
3. Because `R` reproduces constants, `R[P − 1μᵀ] = R[P] − 1μᵀ`.
4. The inverse transform adds `μ` back after multiplying by `Vᵀ`. ∎

**Consequence.** `pca_rbf` can only differ from `rbf` by the bead-patch variance outside the 5 PCs. In the sweep the relative difference is ≤ 0.1 % (RMSE).

- Pinned by `test_pca_rbf_is_projection_of_rbf`.
- *Low-rank only pays off as regularisation*: with noisy bead measurements, or with fewer components. That's an open direction.

### The "patchwork" effect

Every imputer keeps the **true** PSF at the bead voxels. With a poor imputer, `H̃` becomes a patchwork: exact rows at scattered beads, wrong rows everywhere else. RL penalises this inconsistency, and the penalty grows with the number of beads.

Check (seed 0, 64×64), SSIM of RL:

| beads | mean PSF at every voxel | mean PSF + true PSF at beads (what `mean` does) |
|---|---|---|
| 25 | 0.8201 | 0.8203 |
| 100 | 0.8226 | 0.8148 |
| 400 | 0.8216 | 0.8010 |

The field-average PSF everywhere gives 0.8223.

- **Why `mean` (≈ `iterative`) gets worse with more beads** in the sweep: this effect.
- **Good imputers don't suffer from it**, because their neighbouring rows already agree with the beads.

## Results

### Demo, single seed

Command: `python simulate_demo.py [--variable-psf] --imputer …`. Settings: 64×64 card, 100 beads (2.4 % of voxels), 30 RL iterations, `seed=0`.

| PSF | Imputer | SSIM noisy | SSIM RL (true `H`) | SSIM RL (imputed `H̃`) | PSF RMSE on imputed rows |
|---|---|---|---|---|---|
| boxcar 3×3 (invariant) | knn | 0.828 | 0.833 | 0.833 | 0.0000 |
| Gaussian 7×7 (variable) | mean | 0.747 | 0.838 | 0.818 | 0.0104 |
| Gaussian 7×7 (variable) | knn | 0.747 | 0.838 | 0.836 | 0.0026 |
| Gaussian 7×7 (variable) | iterative | 0.747 | 0.838 | 0.818 | 0.0104 |

- **Invariant PSF**: imputation is trivially exact, so `H̃ = H`.
- **Variable PSF**: `knn` recovers about 94 % of the SSIM gap between the mean-PSF baseline and the oracle: (0.83642 − 0.81819) / (0.83764 − 0.81819).

### Sweep: 7 imputers × 5 bead counts × 5 seeds

Command: `python sweep.py --outdir docs/figures`, about 2.5 min.

- **Scene**: variable-PSF, 64×64, 30 RL iterations.
- **Seeds**: each seed draws new noise. Bead locations come from `rng([seed, beads])` and are shared by every imputer.
- **Output**: raw and summary CSVs in [`figures/`](figures/).

![Imputer sweep](figures/sweep.png)

*Lines are means and bands ± 1 sd over the 5 seeds. Imputers whose means agree within 0.5 % share one line (`≈`); the tables below keep them separate.*

**PSF RMSE on imputed voxels** (mean ± sd, lower is better):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | 0.01053 ± 0.00014 | 0.01058 ± 0.00013 | 0.01044 ± 0.00009 | 0.01040 ± 0.00004 | 0.01038 ± 0.00006 |
| iterative | 0.01054 ± 0.00014 | 0.01058 ± 0.00013 | 0.01044 ± 0.00009 | 0.01040 ± 0.00004 | 0.01038 ± 0.00006 |
| poly | 0.00689 ± 0.00047 | 0.00605 ± 0.00010 | 0.00587 ± 0.00013 | 0.00568 ± 0.00003 | 0.00561 ± 0.00006 |
| knn | 0.00596 ± 0.00076 | 0.00426 ± 0.00039 | 0.00284 ± 0.00055 | 0.00182 ± 0.00021 | 0.00124 ± 0.00021 |
| gp | 0.00492 ± 0.00173 | 0.00214 ± 0.00101 | 0.00120 ± 0.00026 | 0.00056 ± 0.00005 | 0.00032 ± 0.00002 |
| pca_rbf | 0.00312 ± 0.00136 | 0.00166 ± 0.00065 | 0.00101 ± 0.00053 | 0.00051 ± 0.00020 | 0.00021 ± 0.00010 |
| **rbf** | **0.00312 ± 0.00136** | **0.00166 ± 0.00065** | **0.00101 ± 0.00053** | **0.00051 ± 0.00020** | **0.00021 ± 0.00010** |

**SSIM of RL with imputed `H̃`** (mean ± sd; RL with the true `H` scores 0.8350):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | 0.8197 ± 0.0036 | 0.8180 ± 0.0034 | 0.8166 ± 0.0022 | 0.8097 ± 0.0041 | 0.8007 ± 0.0048 |
| iterative | 0.8197 ± 0.0036 | 0.8180 ± 0.0034 | 0.8166 ± 0.0022 | 0.8097 ± 0.0041 | 0.8007 ± 0.0048 |
| poly | 0.8110 ± 0.0059 | 0.8220 ± 0.0045 | 0.8209 ± 0.0043 | 0.8194 ± 0.0034 | 0.8175 ± 0.0057 |
| knn | 0.8236 ± 0.0067 | 0.8316 ± 0.0012 | 0.8306 ± 0.0040 | 0.8323 ± 0.0028 | 0.8318 ± 0.0042 |
| pca_rbf | 0.8287 ± 0.0060 | 0.8345 ± 0.0033 | 0.8348 ± 0.0033 | 0.8350 ± 0.0033 | 0.8350 ± 0.0033 |
| rbf | 0.8287 ± 0.0060 | 0.8345 ± 0.0033 | 0.8348 ± 0.0033 | 0.8350 ± 0.0033 | 0.8350 ± 0.0033 |
| gp | 0.8304 ± 0.0063 | 0.8354 ± 0.0042 | 0.8356 ± 0.0035 | 0.8356 ± 0.0034 | 0.8354 ± 0.0032 |

**Mean time per imputation** (64×64, averaged over bead counts):

| imputer | poly | mean | rbf | pca_rbf | iterative | gp | knn |
|---|---|---|---|---|---|---|---|
| time | 0.011 s | 0.014 s | 0.025 s | 0.054 s | 0.39 s | 1.3 s | 3.6 s |

**Reading.**

- **`rbf` is the best PSF estimator at every bead count.**
  - At 100 beads its RMSE is 2.8× lower than `knn` and 10× lower than `mean`. At 400 beads it is 6× lower than `knn`.
  - It is also among the fastest.
- **`gp` is second on RMSE** and slightly ahead on SSIM, but within 1 sd of `rbf`.
  - *Its SSIM edges past the true-`H` oracle (0.8356 vs 0.8350), also within 1 sd.* RL stopped at 30 iterations isn't the likelihood optimum, so a slightly smoothed `H̃` can act as mild regularisation. That is not evidence that `gp` beats the truth.
- **SSIM saturates by about 50 beads** for `rbf`, `pca_rbf` and `gp`: within 0.001 of the oracle, which is about 1.2 % of voxels measured. Beyond that, a better PSF doesn't improve the image at this noise level.
- **`knn` keeps improving its RMSE**, but its SSIM plateaus about 0.003 below the oracle.
- **`poly` plateaus** at RMSE ≈ 0.0056: a cubic in `(row, col)` can't follow `σ ∝ r`, which has a kink at the centre. With 25 beads it overfits, giving the lowest SSIM.
- **`mean` ≈ `iterative` gets *worse* with more beads.** This is the patchwork effect above.
- *Caveats*:
  - The scene is small (64×64), the PSF model is a single radially symmetric Gaussian, and bead PSFs are measured noise-free.
  - **Noise model mismatch.** The image noise is `(Poisson(25) − 10)/255`. That is *additive and independent of the signal*, with a +0.059 DC offset, so it is not the Poisson noise RL assumes. RL runs with `β = 0`.
  - With the boxcar PSF this noise dominates the blur, so RL gains little over the noisy input.

## Open directions

All of these use simulated data only.

- **Noisy bead PSFs**: add measurement noise to the bead patches. This is where `pca_rbf` (fewer PCs), RBF `smoothing` and the GP's white-noise term should start to pull ahead of exact interpolation.
- **Harder PSF fields**: anisotropic or astigmatic, off-centre aberration, non-Gaussian (Airy) patches.
- **Bead placement**: compare a grid, random placement and placement weighted towards the field edge.
- **Larger fields**: 128² and up. `H` now builds in milliseconds, so RL is the remaining cost.
- **Signal-dependent noise**: simulate Poisson noise on the signal (`rng.poisson(photons · y) / photons`), or pass the offset to RL as `beta`.
- **3D**: z-stacks with a 3D PSF table.
