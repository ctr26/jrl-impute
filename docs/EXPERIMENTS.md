# Experiments: spatially varying PSF fields and deconvolution

> **What this is.** Controlled comparisons of PSF-field estimators and spatially varying deconvolution,
> on simulations and on **public benchmarks**, all run with `uv` (`uv sync`, then `uv run experiments/<e>.py`).
> Theory is in [`PROOFS.md`](PROOFS.md); the literature map is in [`RESEARCH.md`](RESEARCH.md).
> Raw tables are in [`results/`](../results). Every number below is copied from those files.

## Summary

| # | Question | Data | Headline |
|---|---|---|---|
| E1 | Which estimator recovers a PSF field from sparse noisy beads? | Simulated pupil fields, centred and decentred | Physics 30–50× better when the model is right; the hybrid is best when it is wrong (≤ 2× over baselines) |
| E2 | Does PSF-field accuracy matter after Richardson–Lucy? | `cells3d` objects, simulated optics | **Yes, at high SNR:** the hybrid is within 1.2 dB of the oracle vs 6.4 dB for an invariant PSF (10⁴ photons, strong field). At 100 photons all smoothed/physics fields are within 0.3 dB. Field error predicts PSNR for estimated fields |
| E3 | Can the field be recovered **blind** (no beads)? | `cells3d` with a defocus triplet | **Yes, with diversity:** blind Zernike-quad gives 5.8% field error vs 5.1% from 32 beads, within 0.2 dB of the oracle. Without diversity it stays at the initial guess (31.5%) |
| E4 | How do the baselines place on a public benchmark? | **WaveDiff Euclid-like** PSF field (Liaudat 2023) | Our PSFEx-like baseline reproduces the published PSFEx (9.1% vs 9.5%); PCA+GP 4.2% beats published RCA/MCCD |
| E5 | Does it hold on **real** field-dependent PSFs? | **localize-psf** widefield beads (Zenodo) + simulated twin (E5-sim) | **Yes, modestly.** From 16 beads up the hybrid has the lowest mean error at every size, 5–13% below the best baseline. Hybrid at 128 beads (0.079) ≈ best baseline at all 447 (0.078). Physics needs ≥16 beads and fails to converge in 2 of 12 runs |

```mermaid
flowchart LR
  E1["E1 sim: field recovery"] --> E2["E2 sim: deconvolution quality"]
  E1 --> E3["E3 sim: blind + diversity"]
  E4["E4 public benchmark (WaveDiff)"] -. "validates baselines" .-> E1
  E5["E5 real beads (localize-psf)"] -. "tests physics premise" .-> E1
```

**Estimators compared** (`experiments/psf_fields.py`):

| Name | Family | Literature analogue |
|---|---|---|
| mean (invariant) | single PSF | spatially invariant deconvolution |
| nearest bead / IDW kNN | convex interpolation | Nagy & O'Leary 1998; PROOFS T5 |
| poly pixels | per-pixel polynomial in position | PSFEx (Bertin 2011) |
| PCA+poly | PCA coefficients, polynomial in position | Jee et al. 2007 |
| PCA+RBF | thin-plate RBF on PCA coefficients, CV smoothing | Gentile et al. 2013 (best in their comparison) |
| PCA+GP | Gaussian process on PCA coefficients | PIFF (Jarvis et al. 2021) |
| Seidel-5 | pupil model, third-order centred field | Hopkins 1950; ring deconvolution (Kohli 2025) |
| Zernike-quad-31 | pupil model, every low mode quadratic in position | NAT-style general field |
| hybrid | Zernike-quad + PCA/GP residual (white-noise kernel) | WaveDiff-like physics + data (Liaudat 2023) |

---

## E1: PSF-field recovery from sparse noisy beads (simulation)

`uv run experiments/e1_psf_field_recovery.py` (509 s on 4 cores) → `results/e1.{csv,png}`, `results/e1_summary.md`

**Fair setup.**
- **Same data for every method:** each bead is a noisy z-triplet (−1, 0, +1 rad defocus, 2×10⁴ photons/plane, background 2). Non-parametric methods use the in-focus plane; physics methods use all three.
- **Scoring:** relative L2 error on a 24×24 grid of held-out positions, against the noise-free truth. 3 seeds.
- **Truth fields:**
  - *centred*: in the Seidel-5 class; median 0.33 rad, corner 0.76 rad, Strehl ≥ 0.58.
  - *decentred*: adds nodal-aberration terms, trefoil, quartic defocus and a smooth random residual, so it lies outside both physics classes. Level 1 reaches 1.15 rad at the corner; level 2 doubles that.

![E1](../results/e1.png)

Relative L2 error, mean of 3 seeds:

| field | beads | best baseline | Seidel-5 | Zernike-quad-31 | **hybrid** |
|---|---|---|---|---|---|
| centred L1 | 8 | 0.112 (PCA+RBF) | **0.0024** | 0.017 | 0.023 |
| centred L1 | 128 | 0.024 (PCA+RBF) | **0.0005** | 0.0007 | 0.0043 |
| decentred L1 | 8 | 0.180 (PCA+RBF) | **0.071** | 0.090 | 0.089 |
| decentred L1 | 32 | 0.081 (PCA+RBF) | 0.071 | 0.055 | **0.041** |
| decentred L1 | 128 | 0.032 (PCA+RBF) | 0.072 | 0.052 | **0.026** |
| decentred L2 | 8 | 0.357 (PCA+RBF) | **0.184** | 0.217 | 0.210 |
| decentred L2 | 128 | 0.083 (PCA+GP) | 0.180 | 0.129 | **0.051** |

**Findings.**
- **Physics prior, right class:** 30–50× lower error at every bead count. Hopkins structure is worth far more beads than the non-parametric methods can use.
- **Physics prior, wrong class:** pure physics plateaus at its bias (5–18%). In both decentred cases the best baseline overtakes it at about 64 beads (L1: PCA+RBF 0.051 vs Zernike-quad 0.052; L2: PCA+GP 0.100 vs 0.130).
- **The hybrid is the robust choice.** Its GP residual with a white-noise kernel shrinks to zero when the residual is noise (centred: 0.4%), and follows coherent misfit when there is some (decentred L2: 5.1% vs 8.3%).
- **Among baselines:** local, smoothed interpolants (PCA+RBF, PCA+GP) beat global polynomials (PSFEx, Jee), as in Gentile 2013.
- *Caveats:* scalar pupil, 2-D field, known pupil sampling, a known defocus direction for the triplet, and simulated Poisson data.

---

## E2: Does PSF-field accuracy matter after deconvolution? (simulation)

`uv run experiments/e2_deconvolution.py` → `results/e2.{csv,png}`, `results/e2_summary.md`

**Setup.**
- **Objects:** `cells3d` slice 30 (membrane, nuclei), 256×256.
- **Blur and noise:** the exact sparse per-pixel `H` of the true field, plus Poisson noise at 100, 1000 and 10000 peak photons.
- **Fields compared:** each E1 estimator's field, recovered from the same 32 beads; the oracle; and rank-r product-convolution approximations of the true field (PROOFS T3/T4).
- **Scoring:** PSNR at a fixed 40 RL iterations, and the best over {10, 20, 40, 80, 160} iterations (oracle stopping).

PSNR (dB), best over iterations; strong field (decentred L2), membrane (`results/e2_summary.md` has all four tables, plus the fixed-40-iteration values):

| field used | PSF error | 100 ph | 1000 ph | 10⁴ ph |
|---|---|---|---|---|
| blurred, no deconvolution | | 23.00 | 23.77 | 23.85 |
| **oracle (true H)** | 0 | **26.87** | **29.78** | **32.48** |
| mean (invariant) | 0.430 | 25.08 | 25.94 | 26.08 |
| IDW kNN | 0.208 | 26.21 | 27.79 | 28.46 |
| poly pixels (PSFEx) | 0.144 | 26.58 | 28.78 | 29.89 |
| PCA+RBF (Gentile13) | 0.111 | 26.73 | 29.15 | 30.69 |
| PCA+GP (PIFF-like) | 0.103 | 26.71 | 29.12 | 30.79 |
| Seidel-5 (physics, misspecified) | 0.171 | 26.58 | 28.66 | 29.55 |
| Zernike-quad-31 | 0.111 | 26.67 | 28.99 | 30.11 |
| **hybrid: Zquad + GP residual** | **0.062** | **26.80** | **29.52** | **31.32** |
| true field, rank-1 product-convolution | 0.298 | 17.60 | 17.90 | 17.94 |
| true field, rank-4 | 0.150 | 26.15 | 27.59 | 27.99 |
| true field, rank-8 | 0.061 | 26.69 | 29.14 | 30.82 |
| true field, rank-16 | 0.019 | 26.87 | 29.74 | 32.32 |

![E2](../results/e2.png)

**Findings.**
- **PSF-field accuracy matters most at high SNR.**
  - At 10⁴ photons on the strong field: the invariant PSF loses 6.4 dB to the oracle, the best baseline (PCA+GP) loses 1.7 dB, and the **hybrid loses 1.2 dB**.
  - At 100 photons noise dominates: every smoothed or physics field is within 0.3 dB of the oracle (nearest bead and IDW are 0.66 dB behind), and the invariant PSF loses 1.8 dB.
  - On the mild centred field at 10⁴ photons: physics fits are within 0.01 dB of the oracle, interpolators 0.2–0.7 dB behind, and the invariant PSF 2.0 dB behind.
- **PSF error predicts PSNR, for estimated fields.** At 10⁴ photons on the strong-field membrane, ranking the 11 bead-estimated fields (oracle to invariant) by field error reproduces their PSNR ranking exactly. **Truncated operators do worse at the same error:** rank-4 at 15.0% is 1.8 dB below PCA+poly at 15.0%. Their error is structured rather than diffuse, and they have negative entries.
- **The product-convolution rank behaves as T3 predicts, and too low a rank is dangerous.**
  - Rank 16 (1.9% discarded energy) is within 0.16 dB of the exact operator.
  - Rank 8 (6.1%) is about as good as the hybrid.
  - **Rank 1 is worse than not deconvolving** (17.9 vs 23.9 dB): the truncated operator has negative entries and RL diverges (PROOFS T3, negativity caveat).
- **Oracle stopping matters at low SNR** (fixed 40 iterations vs best: 24.90 vs 26.87 dB for the oracle at 100 photons). Fixed-iteration numbers are in the summary file.
- *Caveats:* simulated optics with exact Poisson statistics, one object slice, one bead draw (32 beads) per field, and plain RL without regularisation.

---

## E3: Blind spatially varying deconvolution with defocus diversity (simulation)

`uv run experiments/e3_blind.py --size 96 --outer 8` → `results/e3.{csv,png}`, `results/e3_summary.md`

**Setup.**
- **Data:** a 96×96 `cells3d` crop, imaged at known defocus offsets {−1, 0, +1} rad through a decentred field (level 1). Data are rendered with the exact per-pixel `H`, to avoid an inverse crime.
- **Reconstruction:**
  - an 8×8 anchor-grid product-convolution with bilinear convex weights;
  - alternating multi-plane RL for `x` and Gauss–Newton on `θ` (analytic Jacobian);
  - 300 RL iterations in total, matched across methods.
- **Comparisons:** oracle field, diffraction-limited PSF, bead-calibrated Zernike-quad (32 beads), and blind with or without diversity.

Results (`results/e3_summary.md`; decentred L1 field, 96² crop, 2000 peak photons):

| method | field rel. L2 | PSNR (dB) | SSIM |
|---|---|---|---|
| oracle field (3 planes) | 0 | 33.09 | 0.904 |
| diffraction-limited PSF (3 planes) | 0.315 | 31.26 | 0.899 |
| bead-calibrated Zernike-quad (32 beads, 3 planes) | 0.051 | 32.77 | 0.902 |
| **blind Seidel-5, 3 planes** | **0.071** | 32.69 | 0.902 |
| **blind Zernike-quad-31, 3 planes** | **0.058** | **32.90** | **0.903** |
| blind Seidel-5, in-focus only | 0.315 | 29.10 | 0.833 |
| blind Zernike-quad-31, in-focus only | 0.315 | 29.10 | 0.833 |

![E3](../results/e3.png)

**Findings.**
- **Blind recovery works when there is defocus diversity.** With no beads, the 31-parameter field reaches 5.8% error, close to the 5.1% from 32 noisy beads. The deconvolution is within 0.19 dB of the oracle and 1.6 dB better than ignoring the aberrations.
- **Without diversity it fails completely.**
  - *Observed:* the in-focus-only fit never leaves `θ = 0`, ending at exactly the diffraction-limited error (0.315).
  - *Partial explanation:* at `φ = 0`, with a centrosymmetric pupil, `F[P]` is real and `F[iZ_j P]` is purely imaginary for every **even** mode `j`. The in-focus intensity derivative `2Re(conj(u)·du)` is therefore exactly zero for defocus, astigmatism and spherical, which are the modes that dominate this field. The twin symmetry (PROOFS T6) also makes `±φ_even` equivalent. The odd (coma) gradients are not zero, and why the optimiser did not move them was *not* investigated.
  - *Consequence:* the in-focus-only images are also worse than using no field correction (29.1 vs 31.3 dB), because that run uses only one plane's photons.
- **The more general model does a little better blind** (Zernike-quad 5.8% vs Seidel-5 7.1%), because the truth is decentred and outside the Seidel class.
- *Caveats:* a thin 2-D object, simulated optics, a known pupil sampling and defocus direction, a single seed and a single field. The cost is about 3× a non-blind run.

---

## E4: Public benchmark: WaveDiff Euclid-like PSF field

`uv run experiments/e4_wavediff_benchmark.py` → `results/e4.csv`, `results/e4_summary.md`

**Data.**
- **Source:** CosmoStat `wf-psf`, `coherent_euclid_dataset` (MIT).
- **Content:** 2000 noisy training stars and 400 noiseless test stars, 32×32 pixels, polychromatic (a spectrum per star).
- **Generator:** 45 Zernikes with quadratic field dependence.
- **Metric:** the paper's per-star pixel RMS (Table 2, ×1 resolution).

| method | Err_rel @2000 | Err_abs @2000 (×1e-5) |
|---|---|---|
| mean PSF | 22.3% | 162.3 |
| IDW kNN | 15.5% | 117.8 |
| poly pixels (PSFEx-like), *ours* | 9.13% | 67.0 |
| **PSFEx (published)** | **9.5%** | **69.2** |
| PCA8+RBF (Gentile13) | 6.04% | 44.2 |
| PCA8+GP (PIFF-like) | 6.03% | 44.1 |
| MCCD (published) | 6.0% | 43.5 |
| RCA (published) | 5.4% | 39.6 |
| Zernike-40 (published) | 4.4% | 32.6 |
| PCA20+RBF | 4.31% | 32.0 |
| **PCA20+GP** | **4.24%** | **31.4** |
| WaveDiff (published) | 0.86% | 6.4 |

**Findings.**
- **The harness reproduces a published baseline:** PSFEx-like gives 67.0 vs 69.2 published. Our evaluation therefore matches the paper's.
- **Simple local interpolation beats published RCA and MCCD** at 2000 stars (PCA20+GP: 4.24% vs 5.4% and 6.0%). With 200 stars, PCA8+GP (8.5%) beats PCA20 (9.5%): rank must scale with data.
- **WaveDiff is ~5× better than every position-only method.** It models the per-star spectrum through a differentiable optical model, which no position-only interpolator can represent. This is the physics + data hybrid argued for in RESEARCH.md §4.
- *Not run:* a physics model on this benchmark, which would need the polychromatic, obscured Euclid pupil and the star spectra. Next step: E4b.

---

## E5: Real field-dependent PSFs: held-out bead prediction

`uv run experiments/e5_real_beads.py` → `results/e5.csv`, `results/e5_summary.md`

**Data.** localize-psf `bead_data.zarr.zip` (Brown et al., QI2lab; Zenodo 10.5281/zenodo.10022862, CC-BY-4.0):
- widefield, NA 1.3, 65 nm pixels;
- 18 planes at 0.25 µm, 2048² field (133 µm);
- 725 isolated, unsaturated beads, 200 held out.

**Protocol.**
- Predict each held-out bead's in-focus PSF.
- Every prediction gets the same optimal amplitude/offset/sub-pixel-shift alignment.
- Physics methods fit planes z0 ± 0.5 µm with per-bead flux, background and tilt, plus a global blur σ selected by training cost.

**Physics-premise checks on real data (independent of the comparison):**
- **The focus field is a low-order polynomial.** Best focus across the field is `4.77 − 0.25x + 0.75y + 0.64r²` planes, with residual **0.046 planes = 11 nm** (x, y ∈ [−1, 1]). That is tilt plus curvature, exactly the Hopkins/NAT structure.
- **The twin ambiguity is real.** Flipping the defocus direction gives an identical cost (469360.63), and the fitted coefficients flip exactly on the even modes (Z4–6, Z11–15, Z22) while the odd modes (Z7–10, Z16–17) are unchanged. That matches PROOFS T6.
- **A scalar pupil model needs extra blur on real data.** Without it, the in-focus residual is 29%; with σ ≈ 1.0–1.2 px (65–78 nm, roughly bead size, pixel integration and vectorial broadening), it falls to 8–9%.

**Quality control (added after a failed first run).**
- **Problem:** in the first run every estimator got *worse* as training beads increased, and so did the mean PSF.
- **Cause:** about 11% of the detected "isolated" beads had a second source in their window. The flux beyond a 6 px radius correlates 0.90 with deviation from the median PSF.
- **Rule:** reject beads with outer flux > 25% or log-flux beyond 3 MAD. That keeps **647 / 725**.
- **Never on shape:** rejecting beads that look unlike the median would bias the comparison towards the invariant PSF.

Results: relative residual on 200 held-out real beads, mean ± std over 3 random training draws (`results/e5_summary.md`):

| method | 8 | 16 | 32 | 64 | 128 | all 447 |
|---|---|---|---|---|---|---|
| mean (invariant) | 0.152 ± 0.007 | 0.109 ± 0.002 | 0.113 ± 0.005 | 0.115 ± 0.005 | 0.110 ± 0.002 | 0.110 |
| IDW kNN | **0.149** ± 0.021 | 0.096 ± 0.001 | 0.101 ± 0.017 | 0.107 ± 0.008 | 0.096 ± 0.008 | 0.096 |
| poly pixels (PSFEx) | 0.196 ± 0.011 | 0.094 ± 0.003 | 0.111 ± 0.026 | 0.102 ± 0.006 | 0.084 ± 0.006 | **0.078** |
| PCA+RBF (Gentile13) | 0.207 ± 0.060 | 0.091 ± 0.003 | 0.095 ± 0.011 | 0.098 ± 0.006 | 0.084 ± 0.005 | 0.080 |
| PCA+GP (PIFF-like) | 0.153 ± 0.008 | 0.102 ± 0.007 | 0.102 ± 0.008 | 0.104 ± 0.011 | 0.086 ± 0.005 | 0.081 |
| physics (Zernike quadratic field + 14 const modes, blur σ) | 0.185 ± 0.086 | 0.084 ± 0.001 | 0.097 ± 0.026 | 0.098 ± 0.025 | 0.082 ± 0.000 | not run |
| **hybrid: physics + GP residual** | 0.213 ± 0.085 | **0.080** ± 0.001 | **0.087** ± 0.009 | **0.086** ± 0.005 | **0.079** ± 0.002 | not run |

**Findings (real data).**
- **From 16 beads up, the hybrid has the lowest mean error at every training size**, 5–13% below the best baseline: 0.080 vs 0.091 at 16, 0.087 vs 0.095 at 32, 0.086 vs 0.098 at 64, 0.079 vs 0.084 at 128.
  - The hybrid at **128 beads** (0.079) roughly matches the best baseline using **all 447** (PSFEx, 0.078).
  - *Physics and hybrid were not run at 447 beads*, for cost.
- **Converged physics fits plateau at 0.082–0.085 regardless of bead count** (16 to 128). That flat level is the model's bias plus the noisy-target floor, the same signature as E5-sim (below).
- **Physics fit failures:** 4 of 15 fits landed in a bad local minimum (error 0.127–0.268): 2 of 3 at 8 beads and 2 of 12 from 16 up. The fits use a single start and no restarts; the hybrid's GP residual partly repairs them (0.094 and 0.091).
  - **Multi-start (PR #10, pending real-data rerun):** `fit_with_blur` now tries 4 theta starts (theta = 0 plus three N(0, 0.3²) draws) at each blur value and keeps the lowest training cost. On E5-sim the full rerun is identical to the single-start results in every unit (15/15 physics fits), so the theta = 0 start already reaches the best training cost there and multi-start costs about 1.5× runtime for no change. Whether it removes the real-data failures above is untested, because `zenodo.org` is unreachable from the current cloud environment.
- **At 8 beads nothing works well.** IDW and the mean PSF are best (≈0.15). The 37-parameter field plus per-bead nuisance parameters is under-determined.
- **Baselines are not monotone in bead count** (e.g. PSFEx 0.094 at 16, 0.111 at 32). This is consistent with residual contaminated beads in random training draws; the cause was *not* verified.
- *Caveats:*
  - The target is a noisy bead, so all methods are compressed towards a floor. The summary's Poisson estimate (≈0.03, gain 1) is indicative only, since the camera gain is unknown.
  - A scalar pupil with fitted Gaussian blur, not vectorial.
  - One dataset, one microscope, one channel.

**E5-sim companion (known truth).** `experiments/e5_sim_beads.py` and `results/e5_sim_summary.md`, merged via PR #4, repeat the E5 protocol on simulated beads that resemble this dataset, with a decentred truth outside both model classes. Against the **noise-free truth**:

| method | 8 | 32 | 128 |
|---|---|---|---|
| best baseline | 0.079 (PCA+RBF) | 0.042 (PCA+RBF) | 0.019 (PCA+RBF / PCA+GP) |
| physics | **0.031** | **0.027** | 0.023 |
| hybrid | 0.036 | 0.028 | **0.016** |

- **Physics wins with few beads; the hybrid wins with many.** This matches E1.
- **Scoring against noisy beads compresses the differences.** Against the noisy held-out beads, the same methods (best baseline, physics, hybrid) span only 0.048–0.052 at 128 beads (floor ≈ 0.045). That explains why the real-data margins above look small.

---

## Reproducing

```bash
uv sync
mkdir -p data/wavediff data/localize_psf
curl -L -o data/wavediff/train_Euclid_res_2000_TrainStars_id_001.npy \
  https://raw.githubusercontent.com/CosmoStat/wf-psf/main/data/coherent_euclid_dataset/train_Euclid_res_2000_TrainStars_id_001.npy
curl -L -o data/wavediff/test_Euclid_res_id_001.npy \
  https://raw.githubusercontent.com/CosmoStat/wf-psf/main/data/coherent_euclid_dataset/test_Euclid_res_id_001.npy
curl -L -o data/localize_psf/bead_data.zarr.zip \
  "https://zenodo.org/records/10022862/files/bead_data.zarr.zip?download=1"
uv run experiments/e1_psf_field_recovery.py
uv run experiments/e2_deconvolution.py
uv run experiments/e3_blind.py --size 96 --outer 8
uv run experiments/e4_wavediff_benchmark.py
uv run experiments/e5_real_beads.py
```

MD5 checksums: `train…id_001.npy` 0a21bc03…, `test…id_001.npy` 88b04f82…, `bead_data.zarr.zip` ef682fe2….
*Unreachable from this environment:* the EPFL deconvolution and SMLM-challenge benchmarks (`bigwww.epfl.ch`, `srm.epfl.ch`, TLS failures).
