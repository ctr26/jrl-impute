# Claims proved in Lean

Build: `cd lean && lake exe cache get && lake build`. CI (`.github/workflows/lean.yml`) also runs `axiom-audit`, so nothing here rests on `sorry` or `native_decide`.

Status: **proved** (theorem compiles), **proved: false as stated** (counterexample proved), **open** (formalisable, not done), **out of scope** (empirical).

Model: `A` is a real `nrays × nvoxels` matrix, `rmatvec` is `Aᵀ`, `beta = sigmaSq = 0`, floating point treated as exact.

| Claim (source) | Theorem | Status | Note |
|---|---|---|---|
| Textbook RL conserves flux: `Σ_i (A x')_i = Σ_i b_i` (`richardson_lucy.py` docstring refs [1,2]) | `rlStepStd_conserves`, `rlStepStd_flux` | proved | Needs `(A x)_i ≠ 0` and nonzero column sums |
| The code's step (`:98`, `:112-113`) divides by `Aᵀ1 + 1` | `rlStepCode_conserves`, `rlStepCode_flux`, `rlStepCode_one_pixel`, `rlStepCode_one_pixel_flux` | proved: deviation from textbook | The `+1` is deliberate and the code never claims conservation. Conserved quantity is `Σ_j (Σ_i A_ij + 1) x'_j = Σ b`, so the forward flux is short by `Σ_j x'_j` every iteration. Concrete: `A = 1, x = 1, b = 1` gives `x' = 1/2`, flux `1/2 ≠ 1` |
| ... with column sums 1, the code reconstructs at half scale | `rlStepCode_flux_half`, `rlStepCode_fixed_half` | proved | If every `Σ_i A_ij = 1` and `A x ≠ 0`, then `Σ_i (A x')_i = Σ b / 2` after every step, so also at any fixed point. Column sums 1 is an idealisation: a `"same"` blur with a PSF summing to 1 has column sums 1 away from the border and `< 1` at it |
| ... per pixel, `A x = b/2` at a fixed point | `fixed_point_example`, `fixed_point_example_pixel` | proved: false as stated | Only the total is halved: `A = (1/2, 1/2)ᵀ`, `b = (1/2, 3/2)`, `x = 1` is a fixed point with `(A x)_0 = 1/2 ≠ b_0/2 = 1/4` |
| ... so the `Rnrm ≤ Rtol = 1e-6` stop (`:121`, `:132`) cannot trigger | `residual_lower`, `rlStepCode_residual_lower` | proved | With column sums 1, `b ≥ 0`, `A x ≠ 0`: `‖b‖² ≤ 4 · nrays · ‖b - A x'‖²` after every step, i.e. `Rnrm ≥ 1/(2√nrays)`; this exceeds `1e-6` unless `nrays ≥ 2.5·10¹¹`. Holds for any data, exact or not; the loop always runs `max_iter` steps |
| Shift `x - min(0, min x) + τ`, `τ > 0`, makes every entry positive (`:96`) | `shift_pos`, `shift_vec_pos` | proved | |
| ... but the shift only runs when `min x < 0` (`:95`), and zeros are absorbing | `shiftGuarded_id`, `rlStepCode_zero`, `zero_stays_zero` | proved | `min x ≥ 0` leaves `x` unchanged; `x_j = 0` gives `x'_j = 0`; so a zero entry of a non-negative start (default `Aᵀb`) is zero after every iteration. The docstring asks for `x0` strictly positive, but the default does not ensure it |
| Iterate stays non-negative (`:113`) | `rlStepCode_nonneg` | proved | Needs `A ≥ 0`, `b ≥ 0`, `x ≥ 0`, `A x > 0` |
| ... when `b` has negative entries | `rlStepCode_neg_data`, `demo_noise_negative` | proved (generic counterexample) | One pixel with `b = -1` gives `x' = -1/2`. The only demo that runs RL is `simulate_demo.py` (`:102`), whose noise `(poisson(25) - 10)/255` (`:54`) is negative where the draw `k` and blurred value satisfy `blur < (10 - k)/255`; `P(poisson(25) ≤ 9) ≈ 2.2·10⁻⁴`, so this needs a rare draw on a near-black pixel. `simulate_demo_variable_psf.py:69` adds similar noise but never calls RL |
| `cropND` window has width `w` (`airy_get_psf.py:111-134`), integer centre | `crop_bounds_width`, `crop_len_iff` | proved (integer centre assumed) | `r - l = w` always, and the slice has length `w` iff `centre ≥ ⌊w/2⌋` (negative `l` wraps in Python), given the right edge fits |
| ... with the real float centre | `pyTrunc`, `crop_float_width`, `crop_float_example` | proved | Centres come from `ndimage.center_of_mass` (`:90`) as floats; `.astype(int)` truncates toward zero. With `l ≥ 0` the width is still `w`; with `l < 0` it shrinks: `c = 5.5`, `w = 40` gives bounds `-14, 25`, width 39. `cropNDv` (`:137-148`) wraps the assignment in `try/except: None`, so every crop whose shape is not exactly `window` is silently dropped (only the surviving centres are returned) |
| Box PSF `ones((k,k))/k**2` sums to 1 (`simulate_demo.py:48`) | `box_psf_sum` | proved | |
| Gaussian PSF `psf_guass` (`simulate_demo_variable_psf.py:50-59`) is a PSF (sums to 1) | — | out of scope (finding) | Not normalised: values `exp(-x²/2σ²) ≤ 1` on a 16×16 grid with `σ = 1/5`, total well above 1, so the blur scales the image; no Lean proof (needs `exp` bounds) |
| Convergence / image quality of the deconvolution and NN imputation | — | out of scope | Empirical |

## General results: early stopping and generalised RL

Every result below holds for arbitrary `A ≥ 0`, `b ≥ 0` and normaliser `d` (no unit column sums, no worked examples). `x'` is one step `x_j v_j / d_j`, `v = Aᵀ(b / A x)`. Each theorem's docstring names the Python change it licenses.

| Result | Theorem | Hypotheses | Code change (`richardson_lucy.py`) |
|---|---|---|---|
| **Likelihood ascent**: `Φ_d(x) = Σ b log(Ax + β) − Σ d x` never decreases, for any `d > 0` (textbook `d = Aᵀ1`; code `d = Aᵀ1 + 1` = L1-penalised Poisson EM) | `PhiB_rlStepB_ge`, `Phi_rlStep_ge`, `Phi_rlStepCode_ge` (`Monotone.lean`) | `x > 0`, `Ax + β > 0` | Log `Phi` each iteration as a monotone progress measure |
| `Φ_d` bounded above by `Σ (b log b − b + β)` | `PhiB_le`, `Phi_le` | `d ≥ Aᵀ1`, `x ≥ 0` | `Phi_max` computable before the loop (`xlogy(b, b)`) |
| **Stopping rule that provably fires**: `Φ(x_{k+1}) − Φ(x_k) < tol` within `⌈(Φ_max − Φ(x0))/tol⌉` steps | `rlB_stop_fires`, `rlCode_stop_fires`, `exists_small_increment` | `x0 > 0`, every ray sees a voxel, every voxel sees a ray with `b > 0` | Replace `if Rnrm[i] <= Rtol` (`:132`) with `if Phi - Phi_prev <= tol` |
| Flux identity: `Σ Ax' = Σ b − Σ_j (d_j − colsum_j) x'_j` | `rlStep_flux`, `rlStep_residual_sum` (`Stopping.lean`) | `d ≠ 0`, `Ax ≠ 0` | — |
| `Rnrm` floor for any `d ≠ Aᵀ1`: `m‖b − Ax'‖² ≥ (Σ (d − colsum) x')²`; code: `Rnrm ≤ Rtol` needs `Σ x' ≤ √m · Rtol · ‖b‖` | `rlStep_residual_lower`, `rlStepCode_residual_lower_general`, `rlStepCode_stop_forces_small_mass`, `fixed_residual_lower` | `A ≥ 0`, `Ax ≠ 0` | Drop the `+1`, or stop on `Phi`/`Xnrm` instead of `Rnrm` |
| Textbook step has zero mean residual | `rlStepStd_residual_sum_zero` | `colsum ≠ 0`, `Ax ≠ 0` | — |
| **KKT stop**: `x' − x = x (v/d − 1)`, and `x` is a fixed point iff `x_j = 0 ∨ v_j = d_j` (stationarity of `Φ_d`) | `rlStep_sub_eq_statResid`, `rlStep_fixed_iff`, `update_norm_zero_iff` | `d ≠ 0` | `if max(abs(x*(v/normalization - 1))) <= tol: break`; `Xnrm` is this residual |
| Iterates bounded: `0 ≤ x_k ≤ Σ b / d` | `rlStep_iterate_bound` | `d > 0`, `A x_k > 0` (assumed per iterate) | Guard `x <= b.sum()/normalization` |
| Scale invariance in `x0`; homogeneity in `b` | `rlStep_smul_x`, `rlStep_smul_b` (`Generalised.lean`) | `c ≠ 0` | Normalise `x0`, `b` freely |
| **Absorbing-zero fix**: start `Aᵀb + τ` keeps every iterate strictly positive for any `d > 0` | `rlStep_iterate_pos_from_shifted_start`, `rlStep_iterate_pos`, `rlStep_iterate_fwd_pos` | `b > 0`, every column has a positive entry | `x = trAb + tau` (`:75`) |
| Background / read noise (`beta`, `sigmaSq`): non-negativity, `Σ d x' ≤ Σ b`, positivity of iterates | `rlStepBg_*`, `rlStepNoise_*` | `β ≥ 0`; with `σ² > 0`, `b ≥ 0` suffices | Default `sigmaSq = tau` |
| Relaxed RL `(1−ω)x + ω·RL(x)`: conservation, same fixed points, non-negativity; safe over-relaxation when `v/d ≥ 1 − 1/ω` | `rlRelax_conserves`, `rlRelax_fixed_iff`, `rlRelax_nonneg_over` | `ω ∈ [0,1]` or per-pixel condition | `x = (1-omega)*x_prev + omega*x_prev*v/normalization` |
| Tunable L1 weight `d = Aᵀ1 + λ`: `Σ Ax' = Σ b − λ Σ x'` | `rlStepL1_conserves`, `rlStepL1_flux` | — | `normalization = A.rmatvec(ones) + lam` |
| Power RL `x (v/d)^p`: non-negative, same fixed points as RL for `p ≠ 0` | `rlPow_nonneg`, `rlPow_fixed_iff_vec` | `x > 0` | `x = x_prev*np.power(v/normalization, p)` |

Not proved: convergence of the iterates, rates, floating-point error. The likelihood stop certifies a small increment, not closeness to the optimum.
