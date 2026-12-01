# Scratchpad — requests and decisions

> Running log of what was asked and what was decided. Newest last.

## 2026 session `claude/go-a4p74k`

- **Request**: "go". No linked issue or PR, and the branch matched `master` at `6c5a51d`, "Attempt with real data".
- **Options offered**: revive + document / docs only / refactor into a package / continue real-data work.
- **Decision**: **Revive + document**.
  - Get the code running on current libraries.
  - Add requirements, a README, a method write-up and diagrams.
  - Make `simulate_demo.py` run end-to-end.
  - Leave the research direction as it is.
- **Judgement calls made while reviving**. Each is flagged in the docs.
  - Impute in **patch space** with voxel coordinates, not in pixel-space `H`. Reason: fully missing rows all get the same value — see the proposition in [method.md](method.md#why-impute-in-patch-space-not-pixel-space).
  - The forward operator is `Hᵀ`, not `H`.
  - RL normalisation is `Aᵀ1`, not `Aᵀ1 + 1`. Reason: the `+1` halves the output — see [richardson_lucy.md](richardson_lucy.md#lemma-2--the-old-aᵀ1--1-normalisation-shrinks-the-solution).
  - Default image is 64×64 (`--scale 8`), so the demo runs in about 4–7 s. The old dense `H` at `scale=4` was about 2 GB.
  - Legacy scripts got import fixes only. Keras-dependent code was left as is.
- **Adversarial review** (subagent): 12 findings, all addressed in a follow-up commit.
  - Tests did not catch an `H` vs `Hᵀ` swap in `deconvolve`. A mutation-checked test now does.
  - The `interp2d` shim returned NaN outside the bead hull. It now falls back to the nearest bead.
  - Missed `np.int`.
  - Zero-sum guard and `beads` validation added.
  - Overstated doc claims corrected: `iterative` vs `mean`, the 92 % figure (now 94 %), Lemma 2 convergence, and the noise model.
  - The `H` build was O(N_v²) in time; it is now vectorised (11 s → 0.01 s at 128²).
  - Verified correct by the reviewer: the forward model, the proofs, every table number, the `beta`/`sigmaSq` semantics, and the legacy import swaps.
- **Questions asked**: where is the real bead data, and which next step: better spatial regressors on simulated data, or the bead z-stacks?
- **Request**: "only use simulated data".
- **Decision**: out of scope: real bead data and `airy_get_psf.py`. Next step: better position-aware imputers, compared on simulated data.
- **Done**:
  - Added the imputers `poly`, `rbf`, `pca_rbf` and `gp` (`CoordRegressor` adaptor).
  - Added `sweep.py`: 7 imputers × 5 bead counts × 5 seeds, writing CSVs and a figure to `docs/figures/`.
  - Headline: `rbf` is the best PSF estimator, and SSIM saturates by about 50 beads.
  - Found and documented the patchwork effect, and the `pca_rbf` ≈ `rbf` lemma.
  - The GP needed a bounded length scale; unbounded, ℓ collapsed to about 1e-5.
- **Second adversarial review** (imputer sweep): 12 findings, all addressed.
  - **GP diagnosis was wrong.** The collapse was an optimiser trap caused by a 1e-6 noise start, not the likelihood optimum. Fixed with a 1e-3 start plus restarts; the LML values were verified.
  - **SSIM is now reported paired per seed.** `gp` beats the oracle in 15/15 runs at ≥ 100 beads. Systematic; the cause is an untested hypothesis.
  - **Tests added**: bead rows survive every imputer (mutation-checked), and the `rbf` fallback for fewer than 3 beads works.
  - **Patchwork effect**: controls reproduced (random-voxel PSFs, 1000 and 2000 beads). It is local and non-monotone beyond the swept range.
  - Markdown tables are now generated from the CSV (`sweep_tables.md`).
- **Open questions for Craig**:
  - Which harder simulated case next: noisy bead PSFs, anisotropic or Airy PSFs, bead placement, or larger fields? Candidates are listed in [method.md](method.md#open-directions).

## 2026-12-01 session `claude/project-thread-ysvx7b` (stacked on `claude/go-a4p74k`)

- **Request**: pick the next harder simulated case (open question above). Offered noisy bead PSFs (recommended), an aberrated PSF field, or bead placement. Work started on noisy beads while Craig decides.
- **Done**:
  - `measure_beads`: Poisson counts at a fixed photon budget per bead, renormalised. `--bead-photons`, default exact (no RNG draws, so earlier results are unchanged).
  - `--denoise-beads`: position-aware imputers also refit the bead rows.
  - `sweep_noise.py`: 7 imputers × {10², 10³, 10⁴, 10⁵, exact} photons × refit off/on × 5 seeds at 100 beads.
  - **GP fix**: with noisy beads the GP collapsed to the mean patch. Now global target scaling and ℓ ≥ 0.02. Exact-bead sweep re-run; `gp` slightly better there too.
  - 4 new tests (34 total); the GP regression test is mutation-checked against the old GP.
- **Headline**: noise reverses the ranking. `rbf` (exact interpolation) is worst at 10² photons; `gp` is best at every level and beats the oracle down to 10⁴ photons; refitting bead rows matters at ≤ 10³.
