import JrlImputeClaims.RichardsonLucy

/-!
# Generalised Richardson–Lucy (`richardson_lucy.py:24-135`)

General theorems for arbitrary nonnegative `A`, `b`, `x` and an arbitrary normaliser `d`
(`rlStep d A b x j = x_j (Aᵀ(b / A x))_j / d_j`), each tied to an update rule the Python can
implement. Floating point is treated as exact.
-/

set_option linter.unusedSectionVars false

noncomputable section

namespace JrlImputeClaims

open Finset

variable {m n : Type*} [Fintype m] [Fintype n]

/-! ## 1. Invariances -/

/-- `A (c x) = c (A x)`. -/
theorem fwd_smul (A : Matrix m n ℝ) (c : ℝ) (x : n → ℝ) (i : m) :
    fwd A (c • x) i = c * fwd A x i := by
  unfold fwd; rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by simp [Pi.smul_apply, smul_eq_mul]; ring

/-- `Aᵀ(b / A(c x)) = c⁻¹ Aᵀ(b / A x)` (no hypotheses; Lean's `y / 0 = 0` matches both sides). -/
theorem backproj_smul_x (A : Matrix m n ℝ) (b : m → ℝ) (c : ℝ) (x : n → ℝ) (j : n) :
    backproj A b (c • x) j = c⁻¹ * backproj A b x j := by
  unfold backproj; rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [fwd_smul, mul_comm c, ← div_div]; ring

/-- Scale invariance in `x`, any normaliser `d`: `rlStep d A b (c • x) = rlStep d A b x` for
`c ≠ 0`. Code consequence: the overall scale of `x0` is irrelevant after one step, so `x0` may be
normalised freely (e.g. `x0 = x0 / x0.max()`) without changing any iterate after the first. -/
theorem rlStep_smul_x (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (c : ℝ) (hc : c ≠ 0)
    (x : n → ℝ) : rlStep d A b (c • x) = rlStep d A b x := by
  funext j
  unfold rlStep
  rw [backproj_smul_x]
  simp only [Pi.smul_apply, smul_eq_mul]
  field_simp

/-- Homogeneity in `b`, any `d`, any `c`: `rlStep d A (c • b) x = c • rlStep d A b x`.
Code consequence: the code may normalise `b` (`b / b.max()`) before the loop and multiply `x`
back by the same factor at the end, with identical results. -/
theorem rlStep_smul_b (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (c : ℝ)
    (x : n → ℝ) : rlStep d A (c • b) x = c • rlStep d A b x := by
  funext j
  unfold rlStep backproj
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [show ∑ i, A i j * (c * b i / fwd A x i) = c * ∑ i, A i j * (b i / fwd A x i) by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring]
  ring

/-! ## 2. Strict positivity persists -/

/-- `A ≥ 0`, `x ≥ 0` give `A x ≥ 0`. -/
theorem fwd_nonneg (A : Matrix m n ℝ) (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hx : ∀ j, 0 ≤ x j)
    (i : m) : 0 ≤ fwd A x i :=
  Finset.sum_nonneg fun j _ => mul_nonneg (hA i j) (hx j)

/-- One positive product `A_ij x_j > 0` makes `(A x)_i > 0`. -/
theorem fwd_pos_of_entry (A : Matrix m n ℝ) (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j)
    (hx : ∀ j, 0 ≤ x j) (i : m) (j : n) (hij : 0 < A i j) (hxj : 0 < x j) :
    0 < fwd A x i := by
  unfold fwd
  have h := Finset.single_le_sum (f := fun k => A i k * x k)
    (fun k _ => mul_nonneg (hA i k) (hx k)) (Finset.mem_univ j)
  have := mul_pos hij hxj
  linarith

/-- `x > 0` and every row of `A` with a positive entry give `A x > 0` (`c > 0` in the code). -/
theorem fwd_pos (A : Matrix m n ℝ) (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j)
    (hx : ∀ j, 0 < x j) (hrow : ∀ i, ∃ j, 0 < A i j) (i : m) : 0 < fwd A x i := by
  obtain ⟨j, hj⟩ := hrow i
  exact fwd_pos_of_entry A x hA (fun k => (hx k).le) i j hj (hx j)

/-- `v_j = (Aᵀ(b / A x))_j > 0` when `b > 0`, `x > 0` and column `j` of `A` has a positive
entry. -/
theorem backproj_pos (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j)
    (hb : ∀ i, 0 < b i) (hx : ∀ j, 0 < x j) (j : n) (hcol : ∃ i, 0 < A i j) :
    0 < backproj A b x j := by
  obtain ⟨i, hi⟩ := hcol
  have hnn : ∀ k, 0 ≤ A k j * (b k / fwd A x k) := fun k =>
    mul_nonneg (hA k j) (div_nonneg (hb k).le (fwd_nonneg A x hA (fun l => (hx l).le) k))
  have hpos : 0 < A i j * (b i / fwd A x i) :=
    mul_pos hi (div_pos (hb i) (fwd_pos_of_entry A x hA (fun l => (hx l).le) i j hi (hx j)))
  unfold backproj
  have h := Finset.single_le_sum (f := fun k => A k j * (b k / fwd A x k))
    (fun k _ => hnn k) (Finset.mem_univ i)
  linarith

/-- Strict positivity persists, any normaliser `d > 0`: if `A ≥ 0`, `b > 0`, `x > 0` and every
column of `A` has a positive entry, then `rlStep d A b x > 0`. No zero is ever created. -/
theorem rlStep_pos (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i) (hx : ∀ j, 0 < x j)
    (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (j : n) : 0 < rlStep d A b x j := by
  unfold rlStep
  exact div_pos (mul_pos (hx j) (backproj_pos A b x hA hb hx j (hcol j))) (hd j)

/-- Every iterate `(rlStep d A b)^[k] x0` is strictly positive when `x0 > 0` (hypotheses of
`rlStep_pos`). Code change: start from a strictly positive `x0` (see
`rlStep_iterate_pos_from_shifted_start`) instead of relying on the guarded shift at `:95-96`;
this removes the absorbing zeros of `zero_stays_zero`. -/
theorem rlStep_iterate_pos (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x0 : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i) (hx0 : ∀ j, 0 < x0 j)
    (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (k : ℕ) (j : n) :
    0 < (rlStep d A b)^[k] x0 j := by
  induction k generalizing j with
  | zero => exact hx0 j
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact rlStep_pos d A b _ hA hb ih hcol hd j

/-- ... and `A x_k > 0` for every iterate when every row of `A` also has a positive entry, so the
code's division `b / c` never divides by zero. -/
theorem rlStep_iterate_fwd_pos (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x0 : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i) (hx0 : ∀ j, 0 < x0 j)
    (hcol : ∀ j, ∃ i, 0 < A i j) (hrow : ∀ i, ∃ j, 0 < A i j) (hd : ∀ j, 0 < d j) (k : ℕ)
    (i : m) : 0 < fwd A ((rlStep d A b)^[k] x0) i :=
  fwd_pos A _ hA (rlStep_iterate_pos d A b x0 hA hb hx0 hcol hd k) hrow i

/-- `Aᵀb` (`trAb = A.rmatvec(b)`, `:69`). -/
def adjoint (A : Matrix m n ℝ) (b : m → ℝ) (j : n) : ℝ := ∑ i, A i j * b i

/-- Code change `x0 = A.rmatvec(b) + tau` (`tau > 0`, e.g. `np.sqrt(eps)`) gives `x0 > 0` for
`A ≥ 0`, `b ≥ 0`. -/
theorem adjoint_add_pos (A : Matrix m n ℝ) (b : m → ℝ) (hA : ∀ i j, 0 ≤ A i j)
    (hb : ∀ i, 0 ≤ b i) (τ : ℝ) (hτ : 0 < τ) (j : n) : 0 < adjoint A b j + τ := by
  have : 0 ≤ adjoint A b j := Finset.sum_nonneg fun i _ => mul_nonneg (hA i j) (hb i)
  linarith

/-- Code change `x0 = np.maximum(A.rmatvec(b), tau)` gives `x0 > 0` for any `A`, `b`. -/
theorem adjoint_max_pos (A : Matrix m n ℝ) (b : m → ℝ) (τ : ℝ) (hτ : 0 < τ) (j : n) :
    0 < max (adjoint A b j) τ := lt_max_of_lt_right hτ

/-- The default `x0 = Aᵀb` is already strictly positive when `b > 0` and every column of `A` has
a positive entry; zeros in `Aᵀb` come only from zero data or empty columns. -/
theorem adjoint_pos (A : Matrix m n ℝ) (b : m → ℝ) (hA : ∀ i j, 0 ≤ A i j)
    (hb : ∀ i, 0 < b i) (hcol : ∀ j, ∃ i, 0 < A i j) (j : n) : 0 < adjoint A b j := by
  obtain ⟨i, hi⟩ := hcol j
  have h := Finset.single_le_sum (f := fun k => A k j * b k)
    (fun k _ => mul_nonneg (hA k j) (hb k).le) (Finset.mem_univ i)
  have := mul_pos hi (hb i)
  unfold adjoint; linarith

/-- Code change: replace `x = trAb` (`:75`) by `x = trAb + tau`. Then every RL iterate is
strictly positive, for any normaliser `d > 0` (including the code's `Aᵀ1 + 1`). -/
theorem rlStep_iterate_pos_from_shifted_start (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (τ : ℝ) (hτ : 0 < τ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i)
    (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (k : ℕ) (j : n) :
    0 < (rlStep d A b)^[k] (fun l => adjoint A b l + τ) j :=
  rlStep_iterate_pos d A b _ hA hb (adjoint_add_pos A b hA (fun i => (hb i).le) τ hτ) hcol hd k j

/-! ## 3. Background / read noise -/

/-- Background RL step with denominator `c = A x + β` (`richardson_lucy.py:100`, `beta`). -/
def rlStepBg (d : n → ℝ) (β : ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  x j * (∑ i, A i j * (b i / (fwd A x i + β))) / d j

/-- Exchange of sums: `Σ_j x_j Σ_i A_ij g_i = Σ_i g_i (A x)_i`. -/
theorem sum_mul_adj (A : Matrix m n ℝ) (g : m → ℝ) (x : n → ℝ) :
    ∑ j, x j * ∑ i, A i j * g i = ∑ i, g i * fwd A x i := by
  unfold fwd
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- With `β = 0` the background step is `rlStep`. -/
theorem rlStepBg_zero (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) :
    rlStepBg d 0 A b x = rlStep d A b x := by
  funext j; simp [rlStepBg, rlStep, backproj]

/-- Background step is non-negative for `A, b, x ≥ 0`, `d ≥ 0`, `A x + β > 0`. Code: valid for
any `beta`; checking `c.min() > 0` before `b / c` is the only guard needed. -/
theorem rlStepBg_nonneg (d : n → ℝ) (β : ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j)
    (hc : ∀ i, 0 < fwd A x i + β) (hd : ∀ j, 0 ≤ d j) (j : n) : 0 ≤ rlStepBg d β A b x j := by
  unfold rlStepBg
  refine div_nonneg (mul_nonneg (hx j) (Finset.sum_nonneg fun i _ => ?_)) (hd j)
  exact mul_nonneg (hA i j) (div_nonneg (hb i) (hc i).le)

/-- Background conservation identity (any `d ≠ 0`, no other hypothesis):
`Σ_j d_j x'_j = Σ_i b_i (A x)_i / ((A x)_i + β)`. Code: `np.dot(normalization, x)` can be checked
against `np.sum(b * Ax / (Ax + beta))` every iteration as an exact consistency test. -/
theorem rlStepBg_conserves (d : n → ℝ) (β : ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) :
    ∑ j, d j * rlStepBg d β A b x j = ∑ i, b i * fwd A x i / (fwd A x i + β) := by
  have h : ∀ j, d j * rlStepBg d β A b x j
      = x j * ∑ i, A i j * (b i / (fwd A x i + β)) := fun j => by
    unfold rlStepBg; have := hd j; field_simp
  simp_rw [h, sum_mul_adj]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- With `β ≥ 0`: `Σ_j d_j x'_j ≤ Σ_i b_i`; the background absorbs flux, never adds it. -/
theorem rlStepBg_conserves_le (d : n → ℝ) (β : ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hβ : 0 ≤ β) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hx : ∀ j, 0 ≤ x j) (hc : ∀ i, 0 < fwd A x i + β) (hd : ∀ j, d j ≠ 0) :
    ∑ j, d j * rlStepBg d β A b x j ≤ ∑ i, b i := by
  rw [rlStepBg_conserves d β A b x hd]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [div_le_iff₀ (hc i)]
  have := fwd_nonneg A x hA hx i
  nlinarith [hb i]

/-- With `β = 0` and `A x ≠ 0`: equality `Σ_j d_j x'_j = Σ_i b_i`. -/
theorem rlStepBg_conserves_eq (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ j, d j * rlStepBg d 0 A b x j = ∑ i, b i := by
  rw [rlStepBg_zero]; exact rlStep_conserves d A b x hd hAx

/-- The code's full read-noise step (`:100-101`): data `b + σ²`, denominator `A x + β + σ²`. -/
def rlStepNoise (d : n → ℝ) (β σsq : ℝ) (A : Matrix m n ℝ) (b : m → ℝ) : (n → ℝ) → n → ℝ :=
  rlStepBg d (β + σsq) A (fun i => b i + σsq)

/-- The code's noise step is non-negative for `β ≥ 0`, `σ² > 0`, `A, b, x ≥ 0`, `d ≥ 0`, with
no `A x > 0` hypothesis: `sigmaSq > 0` alone guards the division. Code change: default `sigmaSq`
to a small positive value (e.g. `tau`) instead of `0.0`. -/
theorem rlStepNoise_nonneg (d : n → ℝ) (β σsq : ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hβ : 0 ≤ β) (hσ : 0 < σsq) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hx : ∀ j, 0 ≤ x j) (hd : ∀ j, 0 ≤ d j) (j : n) : 0 ≤ rlStepNoise d β σsq A b x j :=
  rlStepBg_nonneg d _ A _ x hA (fun i => by linarith [hb i]) hx
    (fun i => by linarith [fwd_nonneg A x hA hx i]) hd j

/-- Noise step: `Σ_j d_j x'_j ≤ Σ_i (b_i + σ²)`. -/
theorem rlStepNoise_conserves_le (d : n → ℝ) (β σsq : ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hβ : 0 ≤ β) (hσ : 0 < σsq) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hx : ∀ j, 0 ≤ x j) (hd : ∀ j, d j ≠ 0) :
    ∑ j, d j * rlStepNoise d β σsq A b x j ≤ ∑ i, (b i + σsq) :=
  rlStepBg_conserves_le d _ A _ x (by linarith) hA (fun i => by linarith [hb i]) hx
    (fun i => by linarith [fwd_nonneg A x hA hx i]) hd

/-- Background step stays strictly positive (`β ≥ 0`, `b > 0`, `x > 0`, every column of `A` with
a positive entry, `d > 0`). -/
theorem rlStepBg_pos (d : n → ℝ) (β : ℝ) (hβ : 0 ≤ β) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i) (hx : ∀ j, 0 < x j)
    (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (j : n) : 0 < rlStepBg d β A b x j := by
  obtain ⟨i, hi⟩ := hcol j
  have hf : ∀ k, 0 ≤ fwd A x k := fwd_nonneg A x hA (fun l => (hx l).le)
  have hfi : 0 < fwd A x i + β := by
    have := fwd_pos_of_entry A x hA (fun l => (hx l).le) i j hi (hx j); linarith
  have hnn : ∀ k, 0 ≤ A k j * (b k / (fwd A x k + β)) := fun k =>
    mul_nonneg (hA k j) (div_nonneg (hb k).le (by linarith [hf k]))
  have hsum := Finset.single_le_sum (f := fun k => A k j * (b k / (fwd A x k + β)))
    (fun k _ => hnn k) (Finset.mem_univ i)
  have hpos : 0 < A i j * (b i / (fwd A x i + β)) := mul_pos hi (div_pos (hb i) hfi)
  unfold rlStepBg
  exact div_pos (mul_pos (hx j) (by linarith)) (hd j)

/-- Every background iterate from `x0 > 0` is strictly positive. -/
theorem rlStepBg_iterate_pos (d : n → ℝ) (β : ℝ) (hβ : 0 ≤ β) (A : Matrix m n ℝ)
    (b : m → ℝ) (x0 : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i)
    (hx0 : ∀ j, 0 < x0 j) (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (k : ℕ) (j : n) :
    0 < (rlStepBg d β A b)^[k] x0 j := by
  induction k generalizing j with
  | zero => exact hx0 j
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact rlStepBg_pos d β hβ A b _ hA hb ih hcol hd j

/-- With `sigmaSq > 0` only `b ≥ 0` is needed (`b + σ² > 0`): every iterate of the code's noise
step from `x0 > 0` is strictly positive. Code change: `sigmaSq = tau` by default together with
`x0 = trAb + tau`. -/
theorem rlStepNoise_iterate_pos (d : n → ℝ) (β σsq : ℝ) (hβ : 0 ≤ β) (hσ : 0 < σsq)
    (A : Matrix m n ℝ) (b : m → ℝ) (x0 : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hx0 : ∀ j, 0 < x0 j) (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (k : ℕ) (j : n) :
    0 < (rlStepNoise d β σsq A b)^[k] x0 j :=
  rlStepBg_iterate_pos d (β + σsq) (by linarith) A _ x0 hA (fun i => by linarith [hb i])
    hx0 hcol hd k j

/-! ## 4. Relaxed (damped / over-relaxed) RL -/

/-- Relaxed RL `x' = (1 - ω) x + ω · rlStep d A b x`. Code:
`x = (1 - omega) * x_prev + omega * np.multiply(x_prev, v) / normalization`. -/
def rlRelax (ω : ℝ) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  (1 - ω) * x j + ω * rlStep d A b x j

/-- Non-negativity of `rlStep` for any `d ≥ 0` (no `A x > 0` needed). -/
theorem rlStep_nonneg_d (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j) (hd : ∀ j, 0 ≤ d j)
    (j : n) : 0 ≤ rlStep d A b x j := by
  unfold rlStep backproj
  refine div_nonneg (mul_nonneg (hx j) (Finset.sum_nonneg fun i _ => ?_)) (hd j)
  exact mul_nonneg (hA i j) (div_nonneg (hb i) (fwd_nonneg A x hA hx i))

/-- Relaxed step is non-negative for `ω ∈ [0, 1]`. -/
theorem rlRelax_nonneg (ω : ℝ) (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1) (d : n → ℝ) (A : Matrix m n ℝ)
    (b : m → ℝ) (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j)
    (hd : ∀ j, 0 ≤ d j) (j : n) : 0 ≤ rlRelax ω d A b x j := by
  unfold rlRelax
  have := rlStep_nonneg_d d A b x hA hb hx hd j
  have := hx j
  have : 0 ≤ 1 - ω := by linarith
  positivity

/-- Relaxed conservation, any `ω`: `Σ_j d_j x'_j = (1 - ω) Σ_j d_j x_j + ω Σ_i b_i`, so
`Σ d x` moves toward `Σ b` geometrically with rate `1 - ω`. -/
theorem rlRelax_conserves (ω : ℝ) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ j, d j * rlRelax ω d A b x j = (1 - ω) * ∑ j, d j * x j + ω * ∑ i, b i := by
  rw [← rlStep_conserves d A b x hd hAx]
  unfold rlRelax
  simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- For `ω ≠ 0` the fixed points of the relaxed step are exactly those of `rlStep`: damping or
over-relaxation never changes the limit set. -/
theorem rlRelax_fixed_iff (ω : ℝ) (hω : ω ≠ 0) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) : rlRelax ω d A b x = x ↔ rlStep d A b x = x := by
  constructor
  · intro h; funext j
    have h1 := congrFun h j
    unfold rlRelax at h1
    have : ω * (rlStep d A b x j - x j) = 0 := by linarith
    rcases mul_eq_zero.mp this with h2 | h2
    · exact absurd h2 hω
    · linarith
  · intro h; funext j
    unfold rlRelax; rw [h]; ring

/-- Multiplicative form (identity): `x'_ω,j = x_j (1 + ω (v_j / d_j - 1))`. Code:
`x = x_prev * (1 + omega * (v / normalization - 1))`. -/
theorem rlRelax_mul_form (ω : ℝ) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (j : n) : rlRelax ω d A b x j = x j * (1 + ω * (backproj A b x j / d j - 1)) := by
  unfold rlRelax rlStep; ring

/-- For `ω > 0`, `r ≥ 1 - 1/ω` implies `1 + ω (r - 1) ≥ 0`. -/
theorem relax_factor_nonneg (ω r : ℝ) (hω : 0 < ω) (hr : 1 - 1 / ω ≤ r) :
    0 ≤ 1 + ω * (r - 1) := by
  have h : ω * (1 - 1 / ω - 1) = -1 := by field_simp; ring
  have := mul_le_mul_of_nonneg_left (sub_le_sub_right hr 1) hω.le
  linarith

/-- For `ω ∈ [0, 1]` the factor `1 + ω (r - 1)` is non-negative for every `r ≥ 0`. -/
theorem relax_factor_nonneg_le_one (ω r : ℝ) (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1) (hr : 0 ≤ r) :
    0 ≤ 1 + ω * (r - 1) := by nlinarith

/-- Safe over-relaxation rule (any `ω > 0`, in particular `ω > 1`): at pixel `j`, if
`v_j / d_j ≥ 1 - 1/ω` then `x'_ω,j ≥ 0`. Code: `ratio = v / normalization;
omega_j = np.where(ratio >= 1 - 1/omega, omega, 1.0)`, then
`x = x_prev * (1 + omega_j * (ratio - 1))` keeps every pixel non-negative. -/
theorem rlRelax_nonneg_over (ω : ℝ) (hω : 0 < ω) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hx : ∀ j, 0 ≤ x j) (j : n)
    (hr : 1 - 1 / ω ≤ backproj A b x j / d j) : 0 ≤ rlRelax ω d A b x j := by
  rw [rlRelax_mul_form]
  exact mul_nonneg (hx j) (relax_factor_nonneg ω _ hω hr)

/-- Relaxed step stays strictly positive for `ω ∈ [0, 1]`. -/
theorem rlRelax_pos (ω : ℝ) (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1) (d : n → ℝ) (A : Matrix m n ℝ)
    (b : m → ℝ) (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i) (hx : ∀ j, 0 < x j)
    (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (j : n) : 0 < rlRelax ω d A b x j := by
  unfold rlRelax
  have h1 := rlStep_pos d A b x hA hb hx hcol hd j
  have h2 := hx j
  rcases eq_or_lt_of_le hω1 with h | h
  · subst h; simpa using h1
  · have : 0 < (1 - ω) * x j := mul_pos (by linarith) h2
    have : 0 ≤ ω * rlStep d A b x j := mul_nonneg hω0 h1.le
    linarith

/-- Every relaxed iterate from `x0 > 0` is strictly positive for `ω ∈ [0, 1]`. -/
theorem rlRelax_iterate_pos (ω : ℝ) (hω0 : 0 ≤ ω) (hω1 : ω ≤ 1) (d : n → ℝ)
    (A : Matrix m n ℝ) (b : m → ℝ) (x0 : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 < b i)
    (hx0 : ∀ j, 0 < x0 j) (hcol : ∀ j, ∃ i, 0 < A i j) (hd : ∀ j, 0 < d j) (k : ℕ) (j : n) :
    0 < (rlRelax ω d A b)^[k] x0 j := by
  induction k generalizing j with
  | zero => exact hx0 j
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact rlRelax_pos ω hω0 hω1 d A b _ hA hb ih hcol hd j

/-! ## 5a. Tunable L1 weight `λ` in the normaliser -/

/-- Normaliser `d = Aᵀ1 + λ` (the code's `+1` is `λ = 1`):
`Σ_j (colSum_j + λ) x'_j = Σ_i b_i`. Code change:
`normalization = A.rmatvec(np.ones(nrays)) + lam`. -/
theorem rlStepL1_conserves (lam : ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hpos : ∀ j, 0 < colSum A j + lam) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ j, (colSum A j + lam) * rlStep (fun j => colSum A j + lam) A b x j = ∑ i, b i :=
  rlStep_conserves _ A b x (fun j => (hpos j).ne') hAx

/-- With `d = Aᵀ1 + λ`: `Σ_i (A x')_i = Σ_i b_i - λ Σ_j x'_j`. `λ = 0` recovers flux
conservation; `λ > 0` trades flux for sparsity (L1 penalty weight). -/
theorem rlStepL1_flux (lam : ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hpos : ∀ j, colSum A j + lam ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, fwd A (rlStep (fun j => colSum A j + lam) A b x) i
      = ∑ i, b i - lam * ∑ j, rlStep (fun j => colSum A j + lam) A b x j := by
  rw [sum_fwd, ← rlStep_conserves (fun j => colSum A j + lam) A b x hpos hAx]
  simp_rw [add_mul, Finset.sum_add_distrib, Finset.mul_sum]
  ring

/-- For `λ ≥ 0` the forward flux after a step never exceeds `Σ b`. -/
theorem rlStepL1_flux_le (lam : ℝ) (hlam : 0 ≤ lam) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j)
    (hpos : ∀ j, 0 < colSum A j + lam) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, fwd A (rlStep (fun j => colSum A j + lam) A b x) i ≤ ∑ i, b i := by
  rw [rlStepL1_flux lam A b x (fun j => (hpos j).ne') hAx]
  have : 0 ≤ ∑ j, rlStep (fun j => colSum A j + lam) A b x j :=
    Finset.sum_nonneg fun j _ => rlStep_nonneg_d _ A b x hA hb hx (fun j => (hpos j).le) j
  nlinarith

/-! ## 5b. Power-accelerated RL -/

/-- Power-accelerated RL `x'_j = x_j (v_j / d_j)^p` (`Real.rpow`). Code:
`x = x_prev * np.power(v / normalization, p)`. -/
def rlPow (p : ℝ) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  x j * (backproj A b x j / d j) ^ p

/-- `p = 1` is plain RL. -/
theorem rlPow_one (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) :
    rlPow 1 d A b x = rlStep d A b x := by
  funext j; simp [rlPow, rlStep, Real.rpow_one, mul_div_assoc]

/-- Power RL is non-negative for any real `p` (with `A, b, x ≥ 0`, `d ≥ 0`). -/
theorem rlPow_nonneg (p : ℝ) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j) (hd : ∀ j, 0 ≤ d j)
    (j : n) : 0 ≤ rlPow p d A b x j := by
  unfold rlPow
  have hv : 0 ≤ backproj A b x j := Finset.sum_nonneg fun i _ =>
    mul_nonneg (hA i j) (div_nonneg (hb i) (fwd_nonneg A x hA hx i))
  exact mul_nonneg (hx j) (Real.rpow_nonneg (div_nonneg hv (hd j)) p)

/-- `r^p = 1 ↔ r = 1` for `r ≥ 0`, `p ≠ 0`. -/
theorem rpow_eq_one_iff_of_nonneg (r p : ℝ) (hr : 0 ≤ r) (hp : p ≠ 0) :
    r ^ p = 1 ↔ r = 1 := by
  constructor
  · intro h
    have := Real.rpow_rpow_inv hr hp
    rw [h, Real.one_rpow] at this
    exact this.symm
  · intro h; rw [h, Real.one_rpow]

/-- Pixelwise, for `x_j > 0` and `v_j / d_j ≥ 0`, power RL fixes `x_j` iff `rlStep` does. -/
theorem rlPow_fixed_iff (p : ℝ) (hp : p ≠ 0) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (j : n) (hxj : 0 < x j) (hr : 0 ≤ backproj A b x j / d j) :
    rlPow p d A b x j = x j ↔ rlStep d A b x j = x j := by
  have e1 : rlPow p d A b x j = x j ↔ (backproj A b x j / d j) ^ p = 1 := by
    unfold rlPow
    constructor
    · intro h; exact mul_left_cancel₀ hxj.ne' (h.trans (mul_one _).symm)
    · intro h; rw [h, mul_one]
  have e2 : rlStep d A b x j = x j ↔ backproj A b x j / d j = 1 := by
    unfold rlStep
    rw [mul_div_assoc]
    constructor
    · intro h; exact mul_left_cancel₀ hxj.ne' (h.trans (mul_one _).symm)
    · intro h; rw [h, mul_one]
  rw [e1, e2, rpow_eq_one_iff_of_nonneg _ _ hr hp]

/-- For `x > 0` and `p ≠ 0`: `rlPow p d A b x = x ↔ rlStep d A b x = x`. Acceleration by `p > 1`
keeps exactly the same (strictly positive) fixed points. -/
theorem rlPow_fixed_iff_vec (p : ℝ) (hp : p ≠ 0) (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) (hx : ∀ j, 0 < x j) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hd : ∀ j, 0 ≤ d j) : rlPow p d A b x = x ↔ rlStep d A b x = x := by
  have hr : ∀ j, 0 ≤ backproj A b x j / d j := fun j => by
    have hv : 0 ≤ backproj A b x j := Finset.sum_nonneg fun i _ =>
      mul_nonneg (hA i j) (div_nonneg (hb i) (fwd_nonneg A x hA (fun l => (hx l).le) i))
    exact div_nonneg hv (hd j)
  constructor
  · intro h; funext j
    exact (rlPow_fixed_iff p hp d A b x j (hx j) (hr j)).mp (congrFun h j)
  · intro h; funext j
    exact (rlPow_fixed_iff p hp d A b x j (hx j) (hr j)).mpr (congrFun h j)

end JrlImputeClaims

end
