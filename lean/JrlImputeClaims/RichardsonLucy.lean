import Mathlib

/-!
# Richardson-Lucy step (`richardson_lucy.py:89-117`)

```python
x = x - min(0,minx) + sigsq                       # :96, only when minx < 0
normalization = A.rmatvec(np.ones(nrays)) + 1     # :98
c = A.matvec(x) + beta + sigmaSq                  # :100
v = A.rmatvec(b / c)                              # :112
x = (np.multiply(x_prev,v)) / normalization       # :113
```

We take `beta = sigmaSq = 0` (so `c = A x`) and model `A` as a real matrix `m × n`
(`nrays × nvoxels`), with `A.rmatvec` the transpose product. Floating point is treated as exact.

* The textbook RL step divides by the column sums `Σ_i A_ij` (`Aᵀ1`); then the
  forward-projected flux `Σ_i (A x')_i` equals `Σ_i b_i` after every step.
* The code divides by `Aᵀ1 + 1`. This is a deliberate deviation from the textbook step (the
  code never claims flux conservation). Then the conserved quantity is `Σ_j (Σ_i A_ij + 1) x'_j`
  and the forward flux falls short of `Σ b` by `Σ_j x'_j` every iteration. If every column sum
  of `A` is 1, the forward flux after every step is exactly `Σ b / 2`, so the relative residual
  `‖b - A x'‖ / ‖b‖` (`Rnrm`, `:121`) is at least `1 / (2 √nrays)` and the stop
  `Rnrm ≤ Rtol = 1e-6` (`:132`) cannot trigger unless `nrays ≥ 2.5 · 10¹¹`.
-/

noncomputable section

namespace JrlImputeClaims

open Finset

variable {m n : Type*} [Fintype m] [Fintype n]

/-- `A.matvec(x)`. -/
def fwd (A : Matrix m n ℝ) (x : n → ℝ) (i : m) : ℝ := ∑ j, A i j * x j

/-- `A.rmatvec(b / (A x))`. -/
def backproj (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  ∑ i, A i j * (b i / fwd A x i)

/-- Column sums `A.rmatvec(ones)`. -/
def colSum (A : Matrix m n ℝ) (j : n) : ℝ := ∑ i, A i j

/-- One RL step with an arbitrary per-voxel normaliser `d`. -/
def rlStep (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  x j * backproj A b x j / d j

/-- The code's step (`richardson_lucy.py:113`): normaliser `Aᵀ1 + 1`. -/
def rlStepCode (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) : n → ℝ :=
  rlStep (fun j => colSum A j + 1) A b x

/-- The textbook step: normaliser `Aᵀ1`. -/
def rlStepStd (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) : n → ℝ :=
  rlStep (colSum A) A b x

/-- `Σ_j x_j (Aᵀ(b / A x))_j = Σ_i b_i` whenever every `(A x)_i ≠ 0`. -/
theorem sum_mul_backproj (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hAx : ∀ i, fwd A x i ≠ 0) : ∑ j, x j * backproj A b x j = ∑ i, b i := by
  unfold backproj
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h : ∑ j, x j * (A i j * (b i / fwd A x i)) = b i / fwd A x i * fwd A x i := by
    unfold fwd
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [h]
  have := hAx i
  first | exact div_mul_cancel₀ _ (hAx i) | field_simp

/-- General conservation law: dividing by `d`, the quantity `Σ_j d_j x'_j` equals `Σ b`. -/
theorem rlStep_conserves (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hd : ∀ j, d j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ j, d j * rlStep d A b x j = ∑ i, b i := by
  have h : ∀ j, d j * rlStep d A b x j = x j * backproj A b x j := fun j => by
    unfold rlStep
    have := hd j
    first | (field_simp; ring) | field_simp
  simp_rw [h]
  exact sum_mul_backproj A b x hAx

/-- J1 (code): with the `+1`, the conserved quantity is `Σ_j (Σ_i A_ij + 1) x'_j = Σ_i b_i`. -/
theorem rlStepCode_conserves (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ j, (colSum A j + 1) * rlStepCode A b x j = ∑ i, b i := by
  refine rlStep_conserves _ A b x (fun j => ?_) hAx
  have : 0 ≤ colSum A j := Finset.sum_nonneg fun i _ => hA i j
  linarith

/-- J1 (textbook): without the `+1`, `Σ_j (Σ_i A_ij) x'_j = Σ_i b_i`. -/
theorem rlStepStd_conserves (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hcs : ∀ j, colSum A j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ j, colSum A j * rlStepStd A b x j = ∑ i, b i :=
  rlStep_conserves _ A b x hcs hAx

/-- Total forward flux equals `Σ_j (Σ_i A_ij) y_j`. -/
theorem sum_fwd (A : Matrix m n ℝ) (y : n → ℝ) : ∑ i, fwd A y i = ∑ j, colSum A j * y j := by
  unfold fwd colSum
  conv_lhs => rw [Finset.sum_comm]
  simp_rw [Finset.sum_mul]

/-- Textbook step: the forward projection of `x'` carries exactly the flux of `b`. -/
theorem rlStepStd_flux (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hcs : ∀ j, colSum A j ≠ 0) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, fwd A (rlStepStd A b x) i = ∑ i, b i := by
  rw [sum_fwd]; exact rlStepStd_conserves A b x hcs hAx

/-- Code step: the forward flux falls short of `Σ b` by `Σ_j x'_j` on every iteration. -/
theorem rlStepCode_flux (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, fwd A (rlStepCode A b x) i = ∑ i, b i - ∑ j, rlStepCode A b x j := by
  rw [sum_fwd, ← rlStepCode_conserves A b x hA hAx]
  simp_rw [add_mul, one_mul, Finset.sum_add_distrib]
  ring

/-- Concrete instance: one pixel, `A = 1`, `x = 1`, `b = 1` gives `x' = 1/2`. -/
theorem rlStepCode_one_pixel :
    rlStepCode (fun _ _ => (1 : ℝ) : Matrix (Fin 1) (Fin 1) ℝ) (fun _ => (1 : ℝ))
      (fun _ => (1 : ℝ)) 0 = 1 / 2 := by
  norm_num [rlStepCode, rlStep, backproj, fwd, colSum]

/-- ... so its forward flux is `1/2`, not `Σ b = 1`. -/
theorem rlStepCode_one_pixel_flux :
    ∑ i, fwd (fun _ _ => (1 : ℝ) : Matrix (Fin 1) (Fin 1) ℝ)
      (rlStepCode (fun _ _ => (1 : ℝ) : Matrix (Fin 1) (Fin 1) ℝ) (fun _ => (1 : ℝ))
        (fun _ => (1 : ℝ))) i = 1 / 2 := by
  norm_num [rlStepCode, rlStep, backproj, fwd, colSum]

/-- With every column sum of `A` equal to 1, the forward flux after every code step is exactly
half the data flux: `Σ_i (A x')_i = Σ_i b_i / 2`. -/
theorem rlStepCode_flux_half (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hcs : ∀ j, colSum A j = 1) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, fwd A (rlStepCode A b x) i = (∑ i, b i) / 2 := by
  have hc : ∑ j, (colSum A j + 1) * rlStepCode A b x j = ∑ i, b i :=
    rlStep_conserves (fun j => colSum A j + 1) A b x
      (fun j => by rw [hcs j]; norm_num) hAx
  have h2 : ∑ j, (colSum A j + 1) * rlStepCode A b x j = 2 * ∑ j, rlStepCode A b x j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hcs j]; ring
  have hs : ∑ i, fwd A (rlStepCode A b x) i = ∑ j, rlStepCode A b x j := by
    rw [sum_fwd]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hcs j, one_mul]
  rw [hs]
  linarith

/-- Fixed points: with column sums 1, a fixed point `x` of the code step with `A x ≠ 0` has
total forward flux `Σ b / 2` (half-scale reconstruction). -/
theorem rlStepCode_fixed_half (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hcs : ∀ j, colSum A j = 1) (hAx : ∀ i, fwd A x i ≠ 0) (hfix : rlStepCode A b x = x) :
    ∑ i, fwd A x i = (∑ i, b i) / 2 := by
  have h := rlStepCode_flux_half A b x hcs hAx
  rw [hfix] at h
  exact h

/-- The per-pixel form `A x = b / 2` at a fixed point is false: two rays, one voxel,
`A = (1/2, 1/2)ᵀ` (column sum 1), `b = (1/2, 3/2)`, `x = 1` is a fixed point ... -/
theorem fixed_point_example :
    rlStepCode (fun _ _ => (1 / 2 : ℝ) : Matrix (Fin 2) (Fin 1) ℝ) ![1 / 2, 3 / 2]
      (fun _ => (1 : ℝ)) 0 = 1 := by
  norm_num [rlStepCode, rlStep, backproj, fwd, colSum, Fin.sum_univ_two]

/-- ... but `(A x)_0 = 1/2 ≠ b_0 / 2 = 1/4`. -/
theorem fixed_point_example_pixel :
    fwd (fun _ _ => (1 / 2 : ℝ) : Matrix (Fin 2) (Fin 1) ℝ) (fun _ => (1 : ℝ)) 0
      ≠ (![1 / 2, 3 / 2] : Fin 2 → ℝ) 0 / 2 := by
  norm_num [fwd]

/-- A residual whose total is `Σ b / 2` has `‖b‖² ≤ 4 · m · ‖b - y‖²` for `b ≥ 0`. -/
theorem residual_lower (b y : m → ℝ) (hb : ∀ i, 0 ≤ b i)
    (hy : ∑ i, y i = (∑ i, b i) / 2) :
    ∑ i, b i ^ 2 ≤ 4 * (Fintype.card m : ℝ) * ∑ i, (b i - y i) ^ 2 := by
  have h1 : ∑ i, b i ^ 2 ≤ (∑ i, b i) ^ 2 := by
    calc ∑ i, b i ^ 2 = ∑ i, b i * b i := by simp_rw [sq]
      _ ≤ ∑ i, b i * ∑ j, b j :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
            (Finset.single_le_sum (fun j _ => hb j) (Finset.mem_univ i)) (hb i)
      _ = (∑ i, b i) ^ 2 := by rw [← Finset.sum_mul, sq]
  have h2 : (∑ i, (b i - y i)) ^ 2 ≤ (Fintype.card m : ℝ) * ∑ i, (b i - y i) ^ 2 := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ => (1 : ℝ)) (fun i => b i - y i)
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_one] at h
    exact h
  have h3 : ∑ i, (b i - y i) = (∑ i, b i) / 2 := by
    rw [Finset.sum_sub_distrib, hy]; ring
  rw [h3] at h2
  have h4 : ((∑ i, b i) / 2) ^ 2 = (∑ i, b i) ^ 2 / 4 := by ring
  rw [h4] at h2
  linarith

/-- Stopping rule: with column sums 1, `b ≥ 0` and `A x ≠ 0`, after any code step
`‖b‖² ≤ 4 · nrays · ‖b - A x'‖²`, i.e. `Rnrm ≥ 1 / (2 √nrays)`. -/
theorem rlStepCode_residual_lower (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hcs : ∀ j, colSum A j = 1) (hb : ∀ i, 0 ≤ b i) (hAx : ∀ i, fwd A x i ≠ 0) :
    ∑ i, b i ^ 2 ≤ 4 * (Fintype.card m : ℝ) * ∑ i, (b i - fwd A (rlStepCode A b x) i) ^ 2 :=
  residual_lower b _ hb (rlStepCode_flux_half A b x hcs hAx)

/-! ## J2: the shift at `:96` -/

/-- `x - min(0, m) + τ` with `m ≤ x_i` and `τ > 0` is strictly positive. -/
theorem shift_pos (xi mn τ : ℝ) (hm : mn ≤ xi) (hτ : 0 < τ) : 0 < xi - min 0 mn + τ := by
  have := min_le_right 0 mn
  linarith

/-- J2 for a whole vector, with `m = min x` (`Finset.univ.inf'`). -/
theorem shift_vec_pos [Nonempty n] (x : n → ℝ) (τ : ℝ) (hτ : 0 < τ) (j : n) :
    0 < x j - min 0 (Finset.univ.inf' Finset.univ_nonempty x) + τ :=
  shift_pos _ _ _ (Finset.inf'_le _ (Finset.mem_univ j)) hτ

/-- The guarded shift at `:95-96`: it runs only when `min x < 0`. -/
def shiftGuarded [Nonempty n] (τ : ℝ) (x : n → ℝ) : n → ℝ :=
  if Finset.univ.inf' Finset.univ_nonempty x < 0 then
    fun j => x j - min 0 (Finset.univ.inf' Finset.univ_nonempty x) + τ
  else x

/-- If `min x ≥ 0`, the guarded shift leaves `x` unchanged (zero entries stay zero). -/
theorem shiftGuarded_id [Nonempty n] (τ : ℝ) (x : n → ℝ)
    (h : 0 ≤ Finset.univ.inf' Finset.univ_nonempty x) : shiftGuarded τ x = x := by
  unfold shiftGuarded
  rw [if_neg (not_lt.mpr h)]

/-- A zero entry stays zero under the code's RL step (no hypotheses needed). -/
theorem rlStepCode_zero (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) (h : x j = 0) :
    rlStepCode A b x j = 0 := by
  unfold rlStepCode rlStep
  rw [h, zero_mul, zero_div]

/-- Hence a zero entry of a non-negative start `x0` (e.g. `Aᵀb`) is zero after every
iteration. -/
theorem zero_stays_zero [Nonempty n] (A : Matrix m n ℝ) (b : m → ℝ) (τ : ℝ) (x0 : n → ℝ)
    (h0 : 0 ≤ Finset.univ.inf' Finset.univ_nonempty x0) (j : n) (hj : x0 j = 0) (k : ℕ) :
    (rlStepCode A b)^[k] (shiftGuarded τ x0) j = 0 := by
  induction k with
  | zero =>
    rw [Function.iterate_zero_apply, shiftGuarded_id τ x0 h0]
    exact hj
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact rlStepCode_zero A b _ j ih

/-! ## J3: non-negativity of the iterate -/

/-- With `A ≥ 0`, `b ≥ 0`, `x ≥ 0` and `A x > 0`, the code's step stays non-negative. -/
theorem rlStepCode_nonneg (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j)
    (hAx : ∀ i, 0 < fwd A x i) (j : n) : 0 ≤ rlStepCode A b x j := by
  unfold rlStepCode rlStep backproj
  have hcs : 0 ≤ colSum A j := Finset.sum_nonneg fun i _ => hA i j
  refine div_nonneg (mul_nonneg (hx j) (Finset.sum_nonneg fun i _ => ?_)) (by linarith)
  exact mul_nonneg (hA i j) (div_nonneg (hb i) (hAx i).le)

/-- Generic counterexample (not tied to the demos' data): one pixel, `A = 1`, `x = 1`,
`b = -1` gives `x' = -1/2 < 0`. -/
theorem rlStepCode_neg_data :
    rlStepCode (fun _ _ => (1 : ℝ) : Matrix (Fin 1) (Fin 1) ℝ) (fun _ => (-1 : ℝ))
      (fun _ => (1 : ℝ)) 0 = -1 / 2 := by
  norm_num [rlStepCode, rlStep, backproj, fwd, colSum]

/-- The noise in `simulate_demo.py:54`, `(poisson(25) - 10) / 255` (the only demo that runs RL,
`:102`), makes a pixel negative wherever the Poisson draw is `k` and the blurred value is below
`(10 - k)/255`. `P(poisson(25) ≤ 9) ≈ 2.2 · 10⁻⁴`, so this needs a near-black pixel and a rare
draw. -/
theorem demo_noise_negative (blur k : ℝ) (h : blur < (10 - k) / 255) :
    blur + (k - 10) / 255 < 0 := by
  linarith

end JrlImputeClaims

end
