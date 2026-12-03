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
| `gp` | `GaussianProcessRegressor`, `C·RBF(ℓ) + White`, 2 optimiser restarts; targets centred on the mean bead patch and scaled by one global sd | yes | ℓ is in field widths, bounded to [0.02, 10]; fitted ℓ ≈ 0.1–0.2 (below) |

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
- **Second fix, found with noisy beads** (see [Noisy bead PSFs](#noisy-bead-psfs)). With any bead noise, the original GP fell back into the ℓ = 1e-5 trap and predicted the mean patch exactly (PSF RMSE identical to `mean` at 10⁴ photons). Two changes:
  - **Global, not per-pixel, target scaling.** `normalize_y=True` scales each of the 49 PSF pixels to unit variance. The dim tail pixels are then mostly Poisson noise, and one shared kernel explains everything as noise. Centring on the mean bead patch and dividing by one global sd keeps the tail pixels small.
  - **Length-scale lower bound 0.02** (about one voxel at 64×64). Even with global scaling, a 1e-5 bound still let the optimiser collapse at 10⁴ photons and below. A length scale below one voxel cannot be resolved by `H` anyway.
  - Single seed, 100 beads. PSF RMSE over all voxels of the raw GP fit (bead rows refitted, before clipping and renormalising), so it differs slightly from the sweep CSV:

    | photons / bead | old GP | per-pixel scaling, ℓ ≥ 0.02 | global scaling, ℓ ≥ 0.02 (now) |
    |---|---|---|---|
    | exact | 0.00105 | 0.00105 | 0.00106 |
    | 10⁴ | 0.01026 (= `mean`) | 0.00206 | 0.00176 |
    | 10³ | 0.01029 (= `mean`) | 0.00310 | 0.00286 |
    | 10² | 0.01060 (= `mean`) | 0.00570 | 0.00525 |

  - On exact beads the change is neutral to slightly positive; the sweep below was re-run with it.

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
- *Low-rank only pays off as regularisation*: with noisy bead measurements, or with fewer components. With noisy beads it does: see [Noisy bead PSFs](#noisy-bead-psfs).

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

Command: `python sweep.py --outdir docs/figures`, about 4 min.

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
| gp | 0.00409 ± 0.00109 | 0.00184 ± 0.00052 | 0.00113 ± 0.00019 | 0.00059 ± 0.00004 | 0.00035 ± 0.00003 |

**ΔSSIM vs true `H`, paired per seed** (mean ± sd; in brackets, the runs where the imputed `H` beat the oracle):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | -0.0152 ± 0.0014 (0/5) | -0.0170 ± 0.0018 (0/5) | -0.0184 ± 0.0030 (0/5) | -0.0253 ± 0.0042 (0/5) | -0.0343 ± 0.0026 (0/5) |
| knn | -0.0113 ± 0.0036 (0/5) | -0.0034 ± 0.0025 (1/5) | -0.0044 ± 0.0020 (0/5) | -0.0026 ± 0.0010 (0/5) | -0.0032 ± 0.0026 (1/5) |
| iterative | -0.0153 ± 0.0014 (0/5) | -0.0170 ± 0.0018 (0/5) | -0.0184 ± 0.0030 (0/5) | -0.0253 ± 0.0042 (0/5) | -0.0343 ± 0.0026 (0/5) |
| poly | -0.0240 ± 0.0070 (0/5) | -0.0130 ± 0.0047 (0/5) | -0.0141 ± 0.0023 (0/5) | -0.0156 ± 0.0015 (0/5) | -0.0175 ± 0.0026 (0/5) |
| rbf | -0.0063 ± 0.0056 (0/5) | -0.0005 ± 0.0004 (0/5) | -0.0002 ± 0.0001 (0/5) | -0.0000 ± 0.0001 (1/5) | -0.0000 ± 0.0000 (3/5) |
| pca_rbf | -0.0063 ± 0.0056 (0/5) | -0.0005 ± 0.0004 (0/5) | -0.0002 ± 0.0001 (0/5) | -0.0000 ± 0.0001 (1/5) | -0.0000 ± 0.0000 (3/5) |
| gp | -0.0016 ± 0.0043 (2/5) | +0.0011 ± 0.0012 (5/5) | +0.0013 ± 0.0003 (5/5) | +0.0010 ± 0.0002 (5/5) | +0.0008 ± 0.0003 (5/5) |

**Raw SSIM of RL with imputed `H̃`** (mean ± sd; RL with the true `H` scores 0.8350; the sd is mostly the noise realisation shared by all imputers):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | 0.8197 ± 0.0036 | 0.8180 ± 0.0034 | 0.8166 ± 0.0022 | 0.8097 ± 0.0041 | 0.8007 ± 0.0048 |
| knn | 0.8236 ± 0.0067 | 0.8316 ± 0.0012 | 0.8306 ± 0.0040 | 0.8323 ± 0.0028 | 0.8318 ± 0.0042 |
| iterative | 0.8197 ± 0.0036 | 0.8180 ± 0.0034 | 0.8166 ± 0.0022 | 0.8097 ± 0.0041 | 0.8007 ± 0.0048 |
| poly | 0.8110 ± 0.0059 | 0.8220 ± 0.0045 | 0.8209 ± 0.0043 | 0.8194 ± 0.0034 | 0.8175 ± 0.0057 |
| rbf | 0.8287 ± 0.0060 | 0.8345 ± 0.0033 | 0.8348 ± 0.0033 | 0.8350 ± 0.0033 | 0.8350 ± 0.0033 |
| pca_rbf | 0.8287 ± 0.0060 | 0.8345 ± 0.0033 | 0.8348 ± 0.0033 | 0.8350 ± 0.0033 | 0.8350 ± 0.0033 |
| gp | 0.8334 ± 0.0037 | 0.8361 ± 0.0042 | 0.8363 ± 0.0034 | 0.8360 ± 0.0034 | 0.8358 ± 0.0032 |

**Mean time per imputation, s** (64×64):

| imputer | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| mean | 0.013 | 0.014 | 0.011 | 0.016 | 0.018 |
| knn | 3.030 | 3.252 | 3.399 | 3.979 | 4.498 |
| iterative | 0.936 | 0.225 | 0.336 | 0.208 | 0.262 |
| poly | 0.008 | 0.011 | 0.018 | 0.012 | 0.009 |
| rbf | 0.010 | 0.015 | 0.021 | 0.039 | 0.065 |
| pca_rbf | 0.007 | 0.026 | 0.050 | 0.044 | 0.089 |
| gp | 0.197 | 0.319 | 0.723 | 2.025 | 10.147 |

**Reading.**

- **`rbf` is the best PSF estimator at every bead count.**
  - At 100 beads its RMSE is 2.8× lower than `knn` and 10× lower than `mean`. At 400 beads it is 6× lower than `knn`.
  - It is also among the fastest.
- **`gp` is second on PSF RMSE, but best on SSIM.**
  - At ≥ 50 beads its paired ΔSSIM vs the true `H` is **positive in 20/20 runs** (+0.0008 to +0.0013 mean). That is a small but systematic edge over the oracle, not noise.
  - *These numbers use the GP fix described in [GP initialisation](#gp-initialisation)*. Before it: 15/15 at ≥ 100 beads, +0.0004 to +0.0006.
  - It is *not* evidence that `gp` recovers the PSF better than the truth: its PSF RMSE is higher than `rbf`.
  - *Untested hypothesis*: RL stopped at 30 iterations isn't the likelihood optimum, so a slightly smoothed `H̃` acts as mild regularisation.
- **SSIM saturates by about 50 beads** (≈ 1.2 % of voxels): paired ΔSSIM is within 0.0005 of the oracle for `rbf` and `pca_rbf`, and `gp` sits slightly above it (+0.0008 to +0.0013). Beyond that, a better PSF doesn't improve the image at this noise level.
- **`knn` keeps improving its RMSE**, but its ΔSSIM plateaus at about −0.003.
- **`poly` plateaus** at RMSE ≈ 0.0056: a cubic in `(row, col)` can't follow `σ ∝ r`, which has a kink at the centre.
  - At 25 beads its RMSE beats `mean` while its SSIM is worse.
  - *Untested hypothesis*: localised errors, e.g. extrapolation outside the bead hull, which pooled RMSE hides.
- **`mean` ≈ `iterative` gets *worse* with more beads.** This is the patchwork effect above.
- **Cost.**
  - `gp` scales steeply with beads: 0.7 s at 100 beads, 10 s at 400.
  - `knn` costs about 3–5 s at every count.
  - `rbf` stays under 0.07 s.
- *Caveats*:
  - The scene is small (64×64), the PSF model is a single radially symmetric Gaussian, and bead PSFs are measured noise-free (see [Noisy bead PSFs](#noisy-bead-psfs) for the noisy case).
  - **Noise model mismatch.** The image noise is `(Poisson(25) − 10)/255`. That is *additive and independent of the signal*, with a +0.059 DC offset, so it is not the Poisson noise RL assumes. RL runs with `β = 0`.
  - With the boxcar PSF this noise dominates the blur, so RL gains little over the noisy input.

### Noisy bead PSFs

Command: `python sweep_noise.py --outdir docs/figures`, about 6 min.

- **Noise model** (`measure_beads`): each bead patch is drawn as Poisson counts at a fixed photon budget per bead, `Poisson(photons · psf)`, then renormalised to sum 1. Levels: 10², 10³, 10⁴, 10⁵ photons and exact. *No background or read noise.*
- **Scene and beads**: as in the sweep above, at **100 beads**. Bead locations come from `rng([seed, beads])` and are shared by every photon level, imputer and setting.
- **Two settings**:
  - *Bead rows as measured*: the noisy bead patches go into `H̃` unchanged (as before).
  - *Bead rows refitted* (`--denoise-beads`): position-aware imputers (`poly`, `rbf`, `pca_rbf`, `gp`) also replace the bead rows with their own prediction there. `mean`, `knn` and `iterative` ignore the switch. `rbf` interpolates exactly, so refitting leaves it unchanged.
- **Headline PSF metric** is RMSE over *all* voxels, because bead rows now carry error too. The CSV also keeps RMSE on non-bead voxels (`psf_rmse`), comparable with the sweep above.

![Noisy beads](figures/noise.png)

*Same conventions as the sweep figure. `mean` ≈ `iterative` share one line (within 3 %).*

Tables: [`figures/noise_tables.md`](figures/noise_tables.md), generated from the CSV. ΔSSIM, paired per seed (mean over 5 seeds; in brackets, runs beating the oracle; two values are as measured / refitted, or `mean` / `iterative`):

| imputer | 10² | 10³ | 10⁴ | 10⁵ | exact |
|---|---|---|---|---|---|
| mean ≈ iterative | −0.038 / −0.039 | −0.019 / −0.020 | −0.018 | −0.018 | −0.018 |
| knn | −0.050 | −0.009 | −0.005 | −0.005 | −0.004 |
| poly (as measured / refitted) | −0.044 / −0.025 | −0.016 / −0.015 | −0.014 / −0.014 | −0.014 / −0.013 | −0.014 / −0.013 |
| rbf | −0.086 | −0.015 | −0.0020 | −0.0004 | −0.0002 |
| pca_rbf (as measured / refitted) | −0.055 / −0.047 | −0.0064 / −0.0059 | −0.0006 / −0.0005 | −0.0004 / −0.0003 | −0.0002 |
| **gp** (as measured / refitted) | −0.025 / **−0.007** | −0.0015 (0/5) / **−0.0005** (1/5) | **+0.0010 / +0.0012** (5/5) | +0.0013 / +0.0014 (5/5) | +0.0013 / +0.0014 (5/5) |

**Reading.**

- **Noise reverses the exact-bead ranking.** `rbf`, the best PSF estimator on exact beads, interpolates the noise. From 10⁴ photons down it is behind `pca_rbf` on PSF RMSE (it ties `gp` at 10⁴) and behind both on SSIM, and at 10² photons it is the *worst* imputer, below `mean` (RMSE 0.0131 vs 0.0106).
- **`gp` is the most robust.** It is best on SSIM at every noise level, still beats the true-`H` oracle in 5/5 runs at 10⁴ photons, and loses only 0.0015 SSIM at 10³. Its fitted white-noise term grows with the noise (about 10⁻³ exact to 0.6 at 10² photons, in scaled units), which is what lets it smooth.
- **Refitting bead rows matters at low photon counts.** With refit, `gp` at 10² photons goes from −0.025 to −0.007, and `poly` from −0.044 to −0.025. At ≥ 10⁴ photons the switch makes almost no difference. Keeping noisy bead rows as measured is a "noisy patchwork": exact-looking but wrong rows next to smooth ones.
- **PSF RMSE and SSIM disagree again.** `pca_rbf` has the lowest RMSE at 10⁴ photons (0.0014 vs 0.0017 for `gp`) yet `gp` gives the better image, as on exact beads.
- **Even `mean` gets worse at 10² photons** (−0.038 vs −0.018): it keeps the noisy bead rows in `H̃`.
- **Practical reading** *(simulated, 7×7 Gaussian PSFs, 100 beads)*: at about 10⁴ photons per bead `gp` still beats RL with the true `H` (ΔSSIM +0.0010, vs +0.0013 on exact beads); at 10³ photons, use `gp` with refitted bead rows. Do not use exact interpolation (`rbf`) on noisy beads without smoothing.
- *Caveats*:
  - Photon counts are per 7×7 bead patch with no background, so they flatter real beads at the same count.
  - `rbf` runs with `smoothing=0`. A tuned smoothing (e.g. by leave-one-out) was not tried and could close much of its gap.
  - `pca_rbf` keeps 5 PCs at every noise level; fewer PCs would smooth more.

### Bead placement

Command: `python sweep_layout.py layout --outdir docs/figures`, about 12 min.

- **Layouts** (`place_beads` in `simulate_demo.py`; field runs from −1 to 1, PSF width grows with radius `r`):
  - `random`: uniform, the same method as every earlier sweep (not the same positions: the seed differs).
  - `grid`: near-square lattice, jittered by at most a quarter cell. When the bead count is not `n_r × n_c` (50 and 200 here), the surplus lattice points are left empty at random, so coverage is slightly uneven.
  - `clustered`: 5 Gaussian clusters (sd 0.08 field widths) at random centres.
  - `centre`: uniform inside `r ≤ 0.5`, so the widest PSFs (corners) must be extrapolated.
  - `edge`: uniform in `r ≥ 0.8`, so the sharp centre must be inferred from the rim.
- **Scene and beads**: 64×64, exact beads, 50 / 100 / 200 beads, 5 seeds.
- **Pairing** (`sweep_layout.bead_sets`): every imputer sees the same beads. For every layout except `grid`, the bead sets are **nested** across counts: one draw per (seed, layout) at 200 beads, sliced to 50 and 100, so clusters keep their centres and only the count changes. The grid is rebuilt for each count.

![Bead placement](figures/layout.png)

*100 beads. Imputers sit side by side at each layout; `mean` ≈ `iterative` and `rbf` ≈ `pca_rbf` give the same values, as in the sweep above.*

Tables for all three bead counts: [`figures/layout_tables.md`](figures/layout_tables.md). PSF RMSE at **100 beads** (geometric mean over 5 seeds):

| imputer | random | grid | clustered | centre | edge |
|---|---|---|---|---|---|
| mean ≈ iterative | 0.0104 | 0.0104 | 0.0120 | 0.0206 | 0.0128 |
| knn | 0.0027 | 0.0017 | 0.0096 | 0.0140 | 0.0112 |
| poly | 0.0058 | 0.0056 | 0.0117 | 0.0169 | 0.0092 |
| rbf ≈ pca_rbf | 0.0010 | **0.0007** | **0.0054** | **0.0045** | 0.0079 |
| gp | 0.0010 | 0.0008 | 0.0065 | 0.0189 | **0.0040** |

**Reading.**

- **A grid gives every imputer its lowest PSF RMSE** (negligibly for `mean` ≈ `iterative`, which ignore position). Against random placement at 100 beads it cuts `rbf` by 26 % and `knn` by 37 %; at 200 beads it halves `rbf` (0.00026 vs 0.00052). *On ΔSSIM the grid is not uniformly better*: `mean` and `iterative` do slightly worse on a grid at every count.
- **Coverage matters more than bead count.** With nested sets, adding beads inside the same 5 clusters barely helps: from 50 to 200 beads `rbf` goes 0.0051 → 0.0048, `gp` 0.0070 → 0.0069, `knn` 0.0095 → 0.0091. 200 clustered beads are 3× worse than 50 random ones for `rbf` (0.0048 vs 0.0016), and worse still for `knn` and `gp`.
- **Where the clusters fall decides the clustered result.** Per-seed `rbf` RMSE at 100 beads ranges 0.0021–0.0148, against 0.0005–0.0015 for random beads.
- **Extrapolation splits the two best imputers.**
  - `centre` (corners extrapolated): `rbf` stays usable (ΔSSIM −0.010 at 100 beads), but `gp` fails (−0.051, PSF RMSE close to `mean`). Away from the data a stationary GP reverts to its mean, here the mean of the centre beads. A check over 3 seeds: mean predicted PSF width in the corners is 0.94 px for `gp`, 0.94 px for the bead mean, 1.41 px for `rbf` and 1.59 px for the truth; the fitted length scale is about 0.07 field widths. The thin-plate spline extrapolates the radial trend instead.
  - `edge` (centre inferred from the rim): `gp` is best (RMSE 0.0040 vs 0.0079 for `rbf`) and beats the true-`H` oracle in 4/5 runs at 50 beads and 5/5 at 100 and 200.
- **No bead count fixes a coverage gap.** From 50 to 200 beads `centre` and `edge` barely move for any imputer (e.g. `rbf` on `edge`: 0.0083 → 0.0077).
- **Practical reading** *(simulated, radially varying Gaussian PSFs)*: spread beads to cover the whole field, ideally on a grid, and make sure the edges are sampled. If the corners cannot be sampled, prefer `rbf` over `gp`.

### Image size

Command: `python sweep_layout.py size --outdir docs/figures`, about 12 min, run alone after the layout sweep so timings are not shared with another job.

- **Sizes**: 64, 128, 256 px (astronaut downscaled 8×, 4×, 2×). The PSF field is defined in field coordinates and the PSF stays 7×7 pixels, so a larger image samples the same smooth field more finely.
- **Beads**: 100 and 400 random, exact, nested; 3 seeds.
- **`knn` skipped at 256 px**: one fit took over 10 minutes in a single, unlogged trial (`--with-knn-256` runs it).

![Image size](figures/size.png)

Tables, including imputation and RL times: [`figures/size_tables.md`](figures/size_tables.md).

**Reading.**

- **PSF accuracy is set mainly by the bead count.** Across 64–256 px every imputer's RMSE stays within a factor of 1.3 (1.8 for `rbf` at 400 beads), while going from 100 to 400 beads cuts `rbf` RMSE 3–7×. *Not a clean invariance*: `rbf` at 100 beads drifts up (0.0008 / 0.0009 / 0.0010) and at 400 beads moves non-monotonically (0.00018 / 0.00027 / 0.00015). With 3 seeds this is within run-to-run noise.
- **The ranking holds at every size.** `gp` and `rbf` stay within 0.002 SSIM of the true-`H` oracle. `gp` is above it in 3/3 runs at 400 beads at every size; at 100 beads its edge shrinks from +0.0016 to −0.0001 (2/3) at 256 px.
- **Cost decides at scale** (mean wall time, 400 beads, 64 → 256 px):
  - `knn`: 5 s → 80 s at 128 px, impractical beyond.
  - `iterative`: 0.25 s → 5.8 s.
  - `gp`: 10.6 s → 13.8 s. Its fit depends on the beads, so it grows only through prediction at more voxels.
  - `rbf`, `pca_rbf`, `poly`, `mean`: under 0.5 s at 256 px.
  - RL with 30 iterations: about 0.02 s at 64 px and 0.2–0.3 s at 256 px, whatever the imputer.
- **Size has no consistent effect on SSIM for the poor imputers.** `mean` moves without a trend (100 beads: −0.018 / −0.016 / −0.020; 400 beads: −0.031 / −0.026 / −0.029). `poly` does get slightly worse with size at both counts (400 beads: −0.017 → −0.024). *Not investigated.*

## Open directions

All of these use simulated data only.

- **Noisy bead PSFs, next steps** (first pass done above): tuned RBF smoothing and number of PCs; background and read noise; noise × bead count.
- **Harder PSF fields**: anisotropic or astigmatic, off-centre aberration, non-Gaussian (Airy) patches.
- **Bead placement, next steps** (first pass done above): why `gp` is unstable on clustered beads; a non-stationary or mean-function GP for extrapolation to unsampled corners; optimal placement for a fixed bead budget.
- **Larger fields, next steps** (first pass done above): fields with more structure than one radial trend, where more pixels per bead could matter; 512² and 3D.
- **Signal-dependent noise**: simulate Poisson noise on the signal (`rng.poisson(photons · y) / photons`), or pass the offset to RL as `beta`.
- **3D**: z-stacks with a 3D PSF table.
