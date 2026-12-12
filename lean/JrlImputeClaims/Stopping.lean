import JrlImputeClaims.RichardsonLucy

/-!
# Stopping criteria for the Richardson-Lucy loop (`richardson_lucy.py:70-135`)

General statements (arbitrary `A`, `b`, `x`, normaliser `d`) about the quantities the loop
computes: `Rnrm = ‖b - A x‖ / ‖b‖`, `Xnrm = ‖x - x_prev‖ / nvoxels`, and `v = A.rmatvec(b / c)`.
-/

noncomputable section

namespace JrlImputeClaims

open Finset

variable {m n : Type*} [Fintype m] [Fintype n]

/-! ## 1. Flux identity for any normaliser -/

/-- **Flux identity (any `d`).** With `d_j ≠ 0` and `(A x)_i ≠ 0`,
`Σ_i (A x')_i = Σ_i b_i - Σ_j (d_j - colSum_j) x'_j`.

Code change: log `flux_deficit = b.sum() - Ax.sum()` each iteration; it equals
`((normalization - A.rmatvec(ones)) * x).sum()` exactly, so it is a free consistency check on
the normaliser (it is `x.sum()` for the code's `+1`, and `0` for the textbook normaliser). -/
theorem rlStep_flux (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, fwd A (rlStep d A b x) i
      = ∑ i, b i - ∑ j, (d j - colSum A j) * rlStep d A b x j := by
  rw [sum_fwd, ← rlStep_conserves d A b x hd hAx, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The summed residual equals the flux deficit: `Σ_i (b_i - (A x')_i) = Σ_j (d_j - colSum_j) x'_j`. -/
theorem rlStep_residual_sum (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, (b i - fwd A (rlStep d A b x) i) = ∑ j, (d j - colSum A j) * rlStep d A b x j := by
  rw [Finset.sum_sub_distrib, rlStep_flux d A b x hd hAx]
  ring

/-! ## 2. Residual lower bound -/

/-- Cauchy-Schwarz with the all-ones vector: `(Σ r)² ≤ m · Σ r²`. -/
theorem sq_sum_le_card_mul (r : m → ℝ) :
    (∑ i, r i) ^ 2 ≤ (Fintype.card m : ℝ) * ∑ i, r i ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ => (1 : ℝ)) r
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    mul_one] at h
  exact h

/-- **Residual floor (any `d`).** `m · ‖b - A x'‖² ≥ (Σ_j (d_j - colSum_j) x'_j)²`.

Code change: whenever `normalization != A.rmatvec(ones)`, the test `Rnrm <= Rtol` has a floor
`|((normalization - A.rmatvec(ones)) * x).sum()| / (sqrt(nrays) * b_norm)`; either use the
textbook normaliser or test the flux-corrected residual. -/
theorem rlStep_residual_lower (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    (∑ j, (d j - colSum A j) * rlStep d A b x j) ^ 2
      ≤ (Fintype.card m : ℝ) * ∑ i, (b i - fwd A (rlStep d A b x) i) ^ 2 := by
  rw [← rlStep_residual_sum d A b x hd hAx]
  exact sq_sum_le_card_mul _

/-- **Code normaliser `Aᵀ1 + 1`:** `m · ‖b - A x'‖² ≥ (Σ_j x'_j)²`, for `A ≥ 0`.

Code change: the code's residual can never be below `x.sum() / sqrt(nrays)`; replace
`normalization = A.rmatvec(ones) + 1` by `A.rmatvec(ones)`, or test
`norm(b - Ax) - x.sum()/sqrt(nrays)`-style flux-corrected residuals. -/
theorem rlStepCode_residual_lower_general (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hAx : ∀ i, fwd A x i ≠ 0) :
    (∑ j, rlStepCode A b x j) ^ 2
      ≤ (Fintype.card m : ℝ) * ∑ i, (b i - fwd A (rlStepCode A b x) i) ^ 2 := by
  have hd : ∀ j, (fun j => colSum A j + 1) j ≠ 0 := fun j => by
    have : 0 ≤ colSum A j := Finset.sum_nonneg fun i _ => hA i j
    simp only; linarith
  have h := rlStep_residual_lower (fun j => colSum A j + 1) A b x hd hAx
  simp only [add_sub_cancel_left, one_mul] at h
  exact h

/-- **When can `Rnrm <= Rtol` fire for the code?** If `‖b - A x'‖² ≤ Rtol² ‖b‖²` then
`(Σ_j x'_j)² ≤ m · Rtol² · ‖b‖²` (i.e. `Σ x' ≤ √nrays · Rtol · ‖b‖`).

Code change: the stop at `:132` can only fire once the reconstruction's total mass is below
`sqrt(nrays) * Rtol * b_norm`; for a non-degenerate image it never fires, so use the textbook
normaliser or a different test. -/
theorem rlStepCode_stop_forces_small_mass (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hAx : ∀ i, fwd A x i ≠ 0) (Rtol : ℝ)
    (hstop : ∑ i, (b i - fwd A (rlStepCode A b x) i) ^ 2 ≤ Rtol ^ 2 * ∑ i, b i ^ 2) :
    (∑ j, rlStepCode A b x j) ^ 2 ≤ (Fintype.card m : ℝ) * Rtol ^ 2 * ∑ i, b i ^ 2 := by
  have h := rlStepCode_residual_lower_general A b x hA hAx
  have hc : (0 : ℝ) ≤ Fintype.card m := Nat.cast_nonneg _
  calc (∑ j, rlStepCode A b x j) ^ 2
      ≤ (Fintype.card m : ℝ) * ∑ i, (b i - fwd A (rlStepCode A b x) i) ^ 2 := h
    _ ≤ (Fintype.card m : ℝ) * (Rtol ^ 2 * ∑ i, b i ^ 2) :=
        mul_le_mul_of_nonneg_left hstop hc
    _ = (Fintype.card m : ℝ) * Rtol ^ 2 * ∑ i, b i ^ 2 := by ring

/-! ## 3. Textbook step: mean residual zero -/

/-- **Textbook normaliser:** `Σ_i (b_i - (A x')_i) = 0` exactly, so a residual test on the
textbook step has no flux floor.

Code change: `normalization = A.rmatvec(np.ones(nrays))` (drop the `+ 1`). -/
theorem rlStepStd_residual_sum_zero (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hcs : ∀ j, colSum A j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, (b i - fwd A (rlStepStd A b x) i) = 0 := by
  unfold rlStepStd
  rw [rlStep_residual_sum _ A b x hcs hAx]
  simp

/-! ## 4. Non-negativity and a uniform bound on the iterates -/

/-- Non-negativity for any positive normaliser. -/
theorem rlStep_nonneg (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, 0 < d j) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j)
    (hAx : ∀ i, 0 < fwd A x i) (j : n) : 0 ≤ rlStep d A b x j := by
  unfold rlStep backproj
  refine div_nonneg (mul_nonneg (hx j) (Finset.sum_nonneg fun i _ => ?_)) (hd j).le
  exact mul_nonneg (hA i j) (div_nonneg (hb i) (hAx i).le)

/-- **Uniform bound (one step).** For `d > 0`, `A, b, x ≥ 0`, `A x > 0`:
`0 ≤ x'_j ≤ (Σ_i b_i) / d_j`.

Code change: a cheap divergence/overflow guard `assert (x <= b.sum() / normalization).all()`
(up to rounding) after each update. -/
theorem rlStep_le_bound (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, 0 < d j) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j)
    (hAx : ∀ i, 0 < fwd A x i) (j : n) : rlStep d A b x j ≤ (∑ i, b i) / d j := by
  have hcons := rlStep_conserves d A b x (fun j => (hd j).ne') (fun i => (hAx i).ne')
  have hnn : ∀ k, 0 ≤ d k * rlStep d A b x k := fun k =>
    mul_nonneg (hd k).le (rlStep_nonneg d A b x hd hA hb hx hAx k)
  have hle : d j * rlStep d A b x j ≤ ∑ i, b i := by
    rw [← hcons]
    exact Finset.single_le_sum (fun k _ => hnn k) (Finset.mem_univ j)
  rw [le_div_iff₀ (hd j)]
  linarith [mul_comm (d j) (rlStep d A b x j)]

/-- Non-negativity persists along the iteration (given `A x_k > 0` at each iterate). -/
theorem rlStep_iterate_nonneg (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x0 : n → ℝ)
    (hd : ∀ j, 0 < d j) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx0 : ∀ j, 0 ≤ x0 j)
    (hAx : ∀ k i, 0 < fwd A ((rlStep d A b)^[k] x0) i) (k : ℕ) (j : n) :
    0 ≤ (rlStep d A b)^[k] x0 j := by
  induction k generalizing j with
  | zero => exact hx0 j
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact rlStep_nonneg d A b _ hd hA hb ih (hAx k) j

/-- **Uniform bound for every iterate `k ≥ 1`:** `0 ≤ x^{(k+1)}_j ≤ (Σ b) / d_j`.

Code change: guard `x <= b.sum() / normalization` every iteration; a violation signals a
numerical failure (e.g. a near-zero `c`), not a property of RL. -/
theorem rlStep_iterate_bound (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x0 : n → ℝ)
    (hd : ∀ j, 0 < d j) (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx0 : ∀ j, 0 ≤ x0 j)
    (hAx : ∀ k i, 0 < fwd A ((rlStep d A b)^[k] x0) i) (k : ℕ) (j : n) :
    0 ≤ (rlStep d A b)^[k + 1] x0 j ∧ (rlStep d A b)^[k + 1] x0 j ≤ (∑ i, b i) / d j := by
  refine ⟨rlStep_iterate_nonneg d A b x0 hd hA hb hx0 hAx (k + 1) j, ?_⟩
  rw [Function.iterate_succ_apply']
  exact rlStep_le_bound d A b _ hd hA hb
    (rlStep_iterate_nonneg d A b x0 hd hA hb hx0 hAx k) (hAx k) j

/-! ## 5. Stationarity (KKT) residual -/

/-- Stationarity residual `s_j = x_j (v_j / d_j - 1)` with `v = Aᵀ(b / A x)`. -/
def statResid (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  x j * (backproj A b x j / d j - 1)

/-- **The update is the KKT residual:** `x'_j - x_j = s_j` (no hypotheses).

Code change: `Xnrm` already measures `‖s‖`; computing `s = x_prev * (v / normalization - 1)`
from the `v` already in the loop gives the same number without storing `x_prev`. -/
theorem rlStep_sub_eq_statResid (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (j : n) : rlStep d A b x j - x j = statResid d A b x j := by
  unfold rlStep statResid
  ring

/-- **Fixed points are exactly the first-order points.** For `d_j ≠ 0`,
`rlStep d A b x = x ↔ ∀ j, x_j = 0 ∨ v_j = d_j`, the stationarity condition of
`Σ_i b_i log (A x)_i - Σ_j d_j x_j` (gradient `v_j - d_j`) on the support of `x`.

Code change: stop when `np.max(np.abs(x * (v / normalization - 1))) <= tol`. -/
theorem rlStep_fixed_iff (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) :
    rlStep d A b x = x ↔ ∀ j, x j = 0 ∨ backproj A b x j = d j := by
  constructor
  · intro h j
    have hj := congrFun h j
    unfold rlStep at hj
    have hdj := hd j
    have : x j * (backproj A b x j - d j) = 0 := by
      field_simp at hj
      linarith
    rcases mul_eq_zero.mp this with h0 | h1
    · exact Or.inl h0
    · exact Or.inr (by linarith)
  · intro h
    funext j
    unfold rlStep
    rcases h j with h0 | h1
    · rw [h0]; simp
    · rw [h1, mul_div_assoc, div_self (hd j), mul_one]

/-- Fixed point iff the stationarity residual vanishes. -/
theorem rlStep_fixed_iff_statResid (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) :
    rlStep d A b x = x ↔ ∀ j, statResid d A b x j = 0 := by
  constructor
  · intro h j
    rw [← rlStep_sub_eq_statResid, congrFun h j, sub_self]
  · intro h
    funext j
    have := rlStep_sub_eq_statResid d A b x j
    rw [h j] at this
    linarith

/-! ## 6. Further criteria -/

/-- **`Xnrm = 0` iff fixed point.** `Σ_j (x'_j - x_j)² = 0 ↔ rlStep d A b x = x`.

Code change: `Xnrm[i] == 0` (or `<= Xtol`) is a legitimate convergence test; add
`if Xnrm[i] <= Xtol: break`. -/
theorem update_norm_zero_iff (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) :
    ∑ j, (rlStep d A b x j - x j) ^ 2 = 0 ↔ rlStep d A b x = x := by
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg _)]
  constructor
  · intro h
    funext j
    have := h j (Finset.mem_univ j)
    have : rlStep d A b x j - x j = 0 := by simpa using this
    linarith
  · intro h j _
    rw [congrFun h j, sub_self]; ring

/-- The update norm equals the stationarity-residual norm. -/
theorem update_norm_eq_statResid_norm (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ)
    (x : n → ℝ) :
    ∑ j, (rlStep d A b x j - x j) ^ 2 = ∑ j, statResid d A b x j ^ 2 := by
  simp_rw [rlStep_sub_eq_statResid]

/-- **Flux at a fixed point (any `d`).** If `x` is a fixed point with `d_j ≠ 0`, `(A x)_i ≠ 0`,
then `Σ_i (b_i - (A x)_i) = Σ_j (d_j - colSum_j) x_j`: the limit itself carries the flux
deficit, so `Rnrm` converges to at least `|Σ_j (d_j - colSum_j) x_j| / (√m ‖b‖)`, not to 0.

Code change: with the `+1` normaliser, replace `Rtol` by a test on `Xnrm`/the KKT residual, or
compare `Rnrm` against its provable limit floor `x.sum() / (sqrt(nrays) * b_norm)`. -/
theorem fixed_residual_sum (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) (hfix : rlStep d A b x = x) :
    ∑ i, (b i - fwd A x i) = ∑ j, (d j - colSum A j) * x j := by
  have h := rlStep_residual_sum d A b x hd hAx
  rw [hfix] at h
  exact h

/-- At a fixed point, `m · ‖b - A x‖² ≥ (Σ_j (d_j - colSum_j) x_j)²`. -/
theorem fixed_residual_lower (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) (hfix : rlStep d A b x = x) :
    (∑ j, (d j - colSum A j) * x j) ^ 2 ≤ (Fintype.card m : ℝ) * ∑ i, (b i - fwd A x i) ^ 2 := by
  rw [← fixed_residual_sum d A b x hd hAx hfix]
  exact sq_sum_le_card_mul _

end JrlImputeClaims

end
