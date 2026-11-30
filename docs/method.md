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
    E --> F[Impute from voxel coords<br/>mean / knn / iterative /<br/>poly / rbf / pca_rbf / gp]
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
| `gp` | `GaussianProcessRegressor`, `C·RBF(ℓ) + White`, 2 optimiser restarts | yes | ℓ is in field widths; fitted ℓ ≈ 0.1–0.2 (below) |

After imputing, every method's patches are projected back onto valid PSFs: clipped to `≥ 0`, renormalised to sum 1, with a mean-bead-PSF fallback for rows that sum to zero.

### Why `iterative` ends up close to `mean`

1. **Uninformative predictors.** For a nuked row, every PSF-column predictor starts at its column mean. A ridge fit with an intercept predicts the target's mean at the predictor centroid, so the PSF columns contribute almost nothing.
2. **The coordinate terms can't help.** Only the two coordinate terms can move the prediction, and they enter *linearly*.
   - For the radial `σ(r)` used here, the best linear fit in `(row, col)` is ≈ 0 by symmetry.
   - PSF pixel values are also non-linear in `σ`.
3. **Even a linear width barely helps.** Making `σ` exactly linear in the column coordinate improved `iterative` only slightly: PSF RMSE 0.0139, against 0.0171 for `mean` and 0.0036 for `knn` (64×64, 100 beads).

### GP initialisation

- With the white-noise term started at 1e-6, the optimiser stopped at sklearn's default lower bound ℓ = 1e-5, and the GP predicted the mean everywhere.
- That was a poor local optimum, *not* the likelihood maximum. Log marginal likelihood (LML), collapsed fit vs a good fit, seed 0:

  | beads | collapsed | good fit |
  |---|---|---|
  | 25 | −1738 | −769 |
  | 100 | −6953 | 4156 |
  | 400 | −27811 | 33888 |

- **Fix**: start the noise at 1e-3. That alone reaches ℓ = 0.178 / 0.187 / 0.097 at 25 / 100 / 400 beads, the same optimum the restarts find.
- `n_restarts_optimizer=2` guards against other local optima. Starting from ℓ = 0.1 can land at LML 3108.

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

**Consequences.**

- **The gap.** `rbf(q) − pca_rbf(q) = (I − VVᵀ)(R[P](q) − μ)`: the component of the interpolated deviation outside the PC subspace.
  - Writing `R[P](q) − μ = Σᵢ wᵢ(q)(Pᵢ − μ)` with cardinal weights `wᵢ(q)` shows it is a weighted sum of the beads' out-of-subspace residuals.
  - The weights can be large when extrapolating, so the gap is *not* bounded by the residual variance alone.
  - In the sweep it is ≤ 0.1 % (relative RMSE).
- **Exact equality for ≤ 6 beads.** There, `n_components = beads − 1` spans every centred bead patch, so `pca_rbf ≡ rbf`.
- Pinned by `test_pca_rbf_is_projection_of_rbf`.
- *Low-rank only pays off as regularisation*: with noisy bead measurements, or with fewer components. That's an open direction.

### The "patchwork" effect

Every imputer keeps the **true** PSF at the bead voxels. With a poor imputer, `H̃` becomes a patchwork: exact rows at scattered beads, wrong rows everywhere else. RL penalises the row-to-row mismatch.

Check (seed 0, 64×64, single seed), SSIM of RL:

| beads | mean PSF at every voxel | mean + **true** PSF at beads (what `mean` does) | mean + **random other voxel's** PSF at beads |
|---|---|---|---|
| 25 | 0.8201 | 0.8203 | 0.8140 |
| 100 | 0.8226 | 0.8148 | 0.8022 |
| 400 | 0.8216 | 0.8010 | 0.7849 |
| 1000 | — | 0.7797 | 0.7330 |
| 2000 | — | 0.7862 | 0.6869 |

The field-average PSF everywhere gives 0.8223.

- **Mismatch, not wrongness, is the cause.**
  - The *true* bead PSFs hurt, even though each one is individually correct.
  - Random other-voxel PSFs hurt more, so the damage scales with how different each row is from its neighbours.
- **The damage is local.** Measured by the independent adversarial review:
  - Pixels at beads change about 7× more than far pixels.
  - Central beads, whose true PSF is narrower than the mean, go dark (Δ ≈ −0.04).
  - Copying bead and adjacent pixels back from the mean-only reconstruction recovers most of the loss at 100 beads: 0.8148 → 0.8198, against 0.8226.
- **Range.** The penalty grows over the swept 25–400 beads, but it isn't monotone beyond that: 1000 beads is worse than 2000. At `N_v` beads it must return to the oracle.
- **Effect on the sweep.** This is why `mean` ≈ `iterative` get *worse* with more beads.
- *Hypothesis, not tested*: good imputers avoid the effect because their neighbouring rows already agree with the beads. The paired ΔSSIM of `rbf`/`gp` approaching 0 is consistent with that.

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

Command: `python sweep.py --outdir docs/figures`, about 3 min.

- **Scene**: variable-PSF, 64×64, 30 RL iterations.
- **Seeds**: each seed draws new noise.
- **Beads**: locations come from `rng([seed, beads])` and are shared by every imputer. The bead sets for different counts are independent draws, not nested.
- **Output**: CSVs, the tables below (`sweep_tables.md`, generated from the CSV) and the figure are in [`figures/`](figures/).

![Imputer sweep](figures/sweep.png)

*Left: geometric mean, band ×/÷ geometric sd. Right: SSIM minus the true-`H` SSIM of the same seed, which cancels the noise realisation every imputer shares. Imputers whose plotted means agree within 0.5 % share one line (`≈`); the tables keep them separate.*

**PSF RMSE on imputed voxels** (mean ± sd over seeds, lower is better):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | 0.01053 ± 0.00014 | 0.01058 ± 0.00013 | 0.01044 ± 0.00009 | 0.01040 ± 0.00004 | 0.01038 ± 0.00006 |
| knn | 0.00596 ± 0.00076 | 0.00426 ± 0.00039 | 0.00284 ± 0.00055 | 0.00182 ± 0.00021 | 0.00124 ± 0.00021 |
| iterative | 0.01054 ± 0.00014 | 0.01058 ± 0.00013 | 0.01044 ± 0.00009 | 0.01040 ± 0.00004 | 0.01038 ± 0.00006 |
| poly | 0.00689 ± 0.00047 | 0.00605 ± 0.00010 | 0.00587 ± 0.00013 | 0.00568 ± 0.00003 | 0.00561 ± 0.00006 |
| rbf | 0.00312 ± 0.00136 | 0.00166 ± 0.00065 | 0.00101 ± 0.00053 | 0.00051 ± 0.00020 | 0.00021 ± 0.00010 |
| pca_rbf | 0.00312 ± 0.00136 | 0.00166 ± 0.00065 | 0.00101 ± 0.00053 | 0.00051 ± 0.00020 | 0.00021 ± 0.00010 |
| gp | 0.00487 ± 0.00171 | 0.00191 ± 0.00051 | 0.00120 ± 0.00026 | 0.00060 ± 0.00004 | 0.00032 ± 0.00002 |

**ΔSSIM vs true `H`, paired per seed** (mean ± sd; in brackets, the runs where the imputed `H` beat the oracle):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | -0.0152 ± 0.0014 (0/5) | -0.0170 ± 0.0018 (0/5) | -0.0184 ± 0.0030 (0/5) | -0.0253 ± 0.0042 (0/5) | -0.0343 ± 0.0026 (0/5) |
| knn | -0.0113 ± 0.0036 (0/5) | -0.0034 ± 0.0025 (1/5) | -0.0044 ± 0.0020 (0/5) | -0.0026 ± 0.0010 (0/5) | -0.0032 ± 0.0026 (1/5) |
| iterative | -0.0153 ± 0.0014 (0/5) | -0.0170 ± 0.0018 (0/5) | -0.0184 ± 0.0030 (0/5) | -0.0253 ± 0.0042 (0/5) | -0.0343 ± 0.0026 (0/5) |
| poly | -0.0240 ± 0.0070 (0/5) | -0.0130 ± 0.0047 (0/5) | -0.0141 ± 0.0023 (0/5) | -0.0156 ± 0.0015 (0/5) | -0.0175 ± 0.0026 (0/5) |
| rbf | -0.0063 ± 0.0056 (0/5) | -0.0005 ± 0.0004 (0/5) | -0.0002 ± 0.0001 (0/5) | -0.0000 ± 0.0001 (1/5) | -0.0000 ± 0.0000 (3/5) |
| pca_rbf | -0.0063 ± 0.0056 (0/5) | -0.0005 ± 0.0004 (0/5) | -0.0002 ± 0.0001 (0/5) | -0.0000 ± 0.0001 (1/5) | -0.0000 ± 0.0000 (3/5) |
| gp | -0.0044 ± 0.0049 (1/5) | +0.0001 ± 0.0017 (2/5) | +0.0006 ± 0.0004 (5/5) | +0.0006 ± 0.0001 (5/5) | +0.0004 ± 0.0003 (5/5) |

**Raw SSIM of RL with imputed `H̃`** (mean ± sd; RL with the true `H` scores 0.8350; the sd is mostly the noise realisation shared by all imputers):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | 0.8197 ± 0.0036 | 0.8180 ± 0.0034 | 0.8166 ± 0.0022 | 0.8097 ± 0.0041 | 0.8007 ± 0.0048 |
| knn | 0.8236 ± 0.0067 | 0.8316 ± 0.0012 | 0.8306 ± 0.0040 | 0.8323 ± 0.0028 | 0.8318 ± 0.0042 |
| iterative | 0.8197 ± 0.0036 | 0.8180 ± 0.0034 | 0.8166 ± 0.0022 | 0.8097 ± 0.0041 | 0.8007 ± 0.0048 |
| poly | 0.8110 ± 0.0059 | 0.8220 ± 0.0045 | 0.8209 ± 0.0043 | 0.8194 ± 0.0034 | 0.8175 ± 0.0057 |
| rbf | 0.8287 ± 0.0060 | 0.8345 ± 0.0033 | 0.8348 ± 0.0033 | 0.8350 ± 0.0033 | 0.8350 ± 0.0033 |
| pca_rbf | 0.8287 ± 0.0060 | 0.8345 ± 0.0033 | 0.8348 ± 0.0033 | 0.8350 ± 0.0033 | 0.8350 ± 0.0033 |
| gp | 0.8306 ± 0.0062 | 0.8351 ± 0.0045 | 0.8356 ± 0.0035 | 0.8356 ± 0.0034 | 0.8354 ± 0.0032 |

**Mean time per imputation, s** (64×64):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | 0.010 | 0.010 | 0.014 | 0.015 | 0.018 |
| knn | 3.042 | 3.291 | 3.497 | 3.810 | 4.571 |
| iterative | 1.037 | 0.249 | 0.229 | 0.209 | 0.280 |
| poly | 0.008 | 0.008 | 0.011 | 0.008 | 0.012 |
| rbf | 0.005 | 0.009 | 0.016 | 0.017 | 0.066 |
| pca_rbf | 0.007 | 0.023 | 0.035 | 0.059 | 0.060 |
| gp | 0.180 | 0.271 | 0.543 | 1.741 | 9.380 |

**Reading.**

- **`rbf` is the best PSF estimator at every bead count.**
  - At 100 beads its RMSE is 2.8× lower than `knn` and 10× lower than `mean`. At 400 beads it is 6× lower than `knn`.
  - It is also among the fastest.
- **`gp` is second on PSF RMSE, but best on SSIM.**
  - At ≥ 100 beads its paired ΔSSIM vs the true `H` is **positive in 15/15 runs** (+0.0004 to +0.0006 mean). That is a small but systematic edge over the oracle, not noise.
  - It is *not* evidence that `gp` recovers the PSF better than the truth: its PSF RMSE is higher than `rbf`.
  - *Untested hypothesis*: RL stopped at 30 iterations isn't the likelihood optimum, so a slightly smoothed `H̃` acts as mild regularisation.
- **SSIM saturates by about 50 beads** (≈ 1.2 % of voxels): paired ΔSSIM is within 0.001 of the oracle for `rbf`, `pca_rbf` and `gp`. Beyond that, a better PSF doesn't improve the image at this noise level.
- **`knn` keeps improving its RMSE**, but its ΔSSIM plateaus at about −0.003.
- **`poly` plateaus** at RMSE ≈ 0.0056: a cubic in `(row, col)` can't follow `σ ∝ r`, which has a kink at the centre.
  - At 25 beads its RMSE beats `mean` while its SSIM is worse.
  - *Untested hypothesis*: localised errors, e.g. extrapolation outside the bead hull, which pooled RMSE hides.
- **`mean` ≈ `iterative` gets *worse* with more beads.** This is the patchwork effect above.
- **Cost.**
  - `gp` scales steeply with beads: 0.5 s at 100 beads, 9.4 s at 400.
  - `knn` costs about 3–5 s at every count.
  - `rbf` stays under 0.07 s.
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
