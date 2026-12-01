# Experiments: spatially varying PSF fields and deconvolution

> **What this is.** Controlled comparisons of PSF-field estimators and spatially varying deconvolution,
> on simulations and on **public benchmarks**, all run with `uv` (`uv sync`, then `uv run experiments/<e>.py`).
> Theory is in [`PROOFS.md`](PROOFS.md); the literature map is in [`RESEARCH.md`](RESEARCH.md).
> Raw tables are in [`results/`](../results). Every number below is copied from those files.

## Summary

| # | Question | Data | Headline |
|---|---|---|---|
| E1 | Which estimator recovers a PSF field from sparse noisy beads? | Simulated pupil fields, centred and decentred | Physics 30–50× better when the model is right; the hybrid is best when it is wrong (≤ 2× over baselines) |
| E2 | Does PSF-field accuracy matter after Richardson–Lucy? | `cells3d` objects, simulated optics | **Yes, at high SNR:** the hybrid is within 1.2 dB of the oracle vs 6.4 dB for an invariant PSF (10⁴ photons, strong field). At 100 photons nearly all fields are within 0.4 dB. PSF error predicts PSNR |
| E3 | Can the field be recovered **blind** (no beads)? | `cells3d` with a defocus triplet | **Yes, with diversity:** blind Zernike-quad gives 5.8% field error vs 5.1% from 32 beads, within 0.2 dB of the oracle. Without diversity it stays at the initial guess (31.5%) |
| E4 | How do the baselines place on a public benchmark? | **WaveDiff Euclid-like** PSF field (Liaudat 2023) | Our PSFEx-like baseline reproduces the published PSFEx (9.1% vs 9.5%); PCA+GP 4.2% beats published RCA/MCCD |
| E5 | Which estimator predicts held-out bead PSFs at realistic optics? | **Simulated** widefield beads (NA 1.3), decentred truth, Poisson noise | Physics wins with few beads (3.1% vs 7.9% for PCA+RBF at n = 8); the hybrid is best at n = 128 (1.6%); physics plateaus at ~2.3% because the truth is outside its model class |
| E5-real | Does the physics premise hold on **real** beads? | **localize-psf** widefield beads (Zenodo) | Premise checks only: focus field is tilt + curvature (11 nm residual), twin flip is exact. The estimator comparison was not run; the project now uses simulated beads only |

```mermaid
flowchart LR
  E1["E1 sim: field recovery"] --> E2["E2 sim: deconvolution quality"]
  E1 --> E3["E3 sim: blind + diversity"]
  E4["E4 public benchmark (WaveDiff)"] -. "validates baselines" .-> E1
  E1 --> E5["E5 sim: held-out beads, realistic optics"]
  E5r["E5-real beads (localize-psf)"] -. "tests physics premise" .-> E1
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

## E5: Held-out bead prediction on simulated widefield beads

`uv run experiments/e5_sim_beads.py` → `results/e5_sim.csv`, `results/e5_sim.png`, `results/e5_sim_summary.md` (full run 71 min; `--quick` for a smoke run)

**Why simulated.** Same protocol, optics, estimators and metric as E5-real below, but the truth is known, so the error against the noise-free PSF and an exact shot-noise floor can be reported.

**Simulation.**
- Optics: NA 1.3, λ 0.515 µm, 65 nm pixels, 21×21 windows; scalar pupil, Noll 2–22; extra Gaussian blur σ = 1.1 px.
- Field: `truth_field(kind="decentred")` (Seidel + nodal terms, trefoil, quartic defocus, smooth random residual), so the truth is **outside** both the polynomial and the physics model classes.
- Beads: 527 at random positions (200 held out, 327 pool); stage defocus −0.5, 0, +0.5 µm; random sub-pixel offset; log-normal flux (median 6×10⁴ photons); background 100 photons/px; Poisson noise.

**Results** (mean relative L2 against the **noise-free** truth, mean over repeats; full tables with ± std and the noisy-target metric in `results/e5_sim_summary.md`):

| method | n = 8 | n = 32 | n = 128 | n = 327 |
|---|---|---|---|---|
| mean (invariant) | 0.099 | 0.094 | 0.092 | 0.092 |
| IDW kNN | 0.081 | 0.057 | 0.035 | 0.027 |
| PCA+RBF (Gentile13) | 0.079 | 0.042 | 0.019 | 0.014 |
| PCA+GP (PIFF-like) | 0.086 | 0.047 | 0.019 | 0.014 |
| physics: Zernike quad + const | **0.031** | **0.027** | 0.023 | not run |
| hybrid: physics + GP residual | 0.036 | 0.028 | **0.016** | not run |

- **Few beads: physics wins** by 2.5× at n = 8 and 1.6× at n = 32.
- **Many beads: the hybrid wins.** Physics plateaus near 0.023 (model misspecification); the GP residual removes most of that by n = 128. PCA+RBF/GP reach 0.014 at n = 327, where physics and hybrid were not run (as in E5-real).
- Physics recovered the true blur (1.1 px) in every fit.
- *Caveat:* against the **noisy** held-out bead, the best methods sit within ~0.01 of the shot-noise floor (≈ 0.045) from n = 64 on, so the noisy-target metric barely separates them there. Use the noise-free column.

---

## E5-real: Real field-dependent PSFs (premise checks only)

`uv run experiments/e5_real_beads.py` (needs the Zenodo download below; no results are committed)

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

*The held-out estimator comparison on real beads was not run.* By project decision the comparison uses simulated beads only (E5 above); the script is kept for reference.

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
uv run experiments/e5_sim_beads.py
uv run experiments/e5_real_beads.py   # optional: real-data premise checks
```

MD5 checksums: `train…id_001.npy` 0a21bc03…, `test…id_001.npy` 88b04f82…, `bead_data.zarr.zip` ef682fe2….
*Unreachable from this environment:* the EPFL deconvolution and SMLM-challenge benchmarks (`bigwww.epfl.ch`, `srm.epfl.ch`, TLS failures).
