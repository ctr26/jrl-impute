# Claims proved in Lean

Build: `cd lean && lake exe cache get && lake build`. CI (`.github/workflows/lean.yml`) also runs `axiom-audit`, so nothing here rests on `sorry` or `native_decide`.

Status: **proved** (theorem compiles), **proved: false as stated** (counterexample proved), **open** (formalisable, not done), **out of scope** (empirical).

Model: `A` is a real `nrays × nvoxels` matrix, `rmatvec` is `Aᵀ`, `beta = sigmaSq = 0`, floating point treated as exact.

| Claim (source) | Theorem | Status | Note |
|---|---|---|---|
| RL step conserves flux: `Σ_i (A x')_i = Σ_i b_i` (textbook RL, `richardson_lucy.py` docstring refs [1,2]) | `rlStepStd_conserves`, `rlStepStd_flux` | proved | Needs `(A x)_i ≠ 0` and nonzero column sums |
| The code's step (`:98`, `:112-113`) divides by `Aᵀ1 + 1` | `rlStepCode_conserves`, `rlStepCode_flux` | proved: **false as stated** | Conserved quantity becomes `Σ_j (Σ_i A_ij + 1) x'_j = Σ b`; the forward flux is short by `Σ_j x'_j` every iteration |
| Shift `x - min(0, min x) + τ`, `τ > 0`, makes every entry positive (`:96`) | `shift_pos`, `shift_vec_pos` | proved | |
| ... but the shift only runs when `min x < 0` (`:95`) | `shift_guarded_zero` | proved | A start `x0 = Aᵀb` with zero entries keeps them; zeros stay zero forever in RL |
| Iterate stays non-negative (`:113`) | `rlStepCode_nonneg` | proved | Needs `A ≥ 0`, `b ≥ 0`, `x ≥ 0`, `A x > 0` |
| ... with the demos' data | `rlStepCode_neg_data`, `demo_noise_negative` | proved: **false as stated** | Noise `(poisson(25) - 16)/255` (`simulate_demo_variable_psf.py:69`; `-10` in `simulate_demo.py:54`) can make `b < 0`; one pixel with `b = -1` gives `x' = -1/2` |
| `cropND` window has width `w` (`airy_get_psf.py:120-134`) | `crop_bounds_width`, `crop_len_iff` | proved | `r - l = w` always, but the slice has length `w` iff `centre ≥ ⌊w/2⌋` (negative `l` wraps in Python), given the right edge fits |
| Box PSF `ones((k,k))/k**2` sums to 1 (`simulate_demo.py:48`) | `box_psf_sum` | proved | |
| Gaussian PSF `psf_guass` (`simulate_demo_variable_psf.py:50-59`) is a PSF (sums to 1) | — | out of scope (finding) | Not normalised: values `exp(-x²/2σ²) ≤ 1` on a 16×16 grid with `σ = 1/5`, total well above 1, so the blur scales the image; no Lean proof (needs `exp` bounds) |
| Convergence / image quality of the deconvolution and NN imputation | — | out of scope | Empirical |
