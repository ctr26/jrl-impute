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
* The code divides by `Aᵀ1 + 1`. Then the conserved quantity is `Σ_j (Σ_i A_ij + 1) x'_j`
  and the forward flux falls short of `Σ b` by `Σ_j x'_j` every iteration.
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
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring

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
  simp_rw [add_mul, one_mul, Finset.sum_add_distrib] <;> ring

/-! ## J2: the shift at `:96` -/

/-- `x - min(0, m) + τ` with `m ≤ x_i` and `τ > 0` is strictly positive. -/
theorem shift_pos (xi mn τ : ℝ) (hm : mn ≤ xi) (hτ : 0 < τ) : 0 < xi - min 0 mn + τ := by
  have := min_le_right 0 mn
  linarith

/-- J2 for a whole vector, with `m = min x` (`Finset.univ.inf'`). -/
theorem shift_vec_pos [Nonempty n] (x : n → ℝ) (τ : ℝ) (hτ : 0 < τ) (j : n) :
    0 < x j - min 0 (Finset.univ.inf' Finset.univ_nonempty x) + τ :=
  shift_pos _ _ _ (Finset.inf'_le _ (Finset.mem_univ j)) hτ

/-- The code only shifts when `minx < 0` (`:95`); an initial guess with `min x = 0` keeps its
zero entries, so positivity of the iterate is not guaranteed by the shift alone. -/
theorem shift_guarded_zero : ¬ (0 < (if (0 : ℝ) < 0 then (0 : ℝ) - min 0 0 + 1 else 0)) := by
  norm_num

/-! ## J3: non-negativity of the iterate -/

/-- With `A ≥ 0`, `b ≥ 0`, `x ≥ 0` and `A x > 0`, the code's step stays non-negative. -/
theorem rlStepCode_nonneg (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j)
    (hAx : ∀ i, 0 < fwd A x i) (j : n) : 0 ≤ rlStepCode A b x j := by
  unfold rlStepCode rlStep backproj
  have hcs : 0 ≤ colSum A j := Finset.sum_nonneg fun i _ => hA i j
  refine div_nonneg (mul_nonneg (hx j) (Finset.sum_nonneg fun i _ => ?_)) (by linarith)
  exact mul_nonneg (hA i j) (div_nonneg (hb i) (hAx i).le)

/-- Counterexample: one pixel, `A = 1`, `x = 1`, `b = -1` gives `x' = -1/2 < 0`. -/
theorem rlStepCode_neg_data :
    rlStepCode (fun _ _ => (1 : ℝ) : Matrix (Fin 1) (Fin 1) ℝ) (fun _ => (-1 : ℝ))
      (fun _ => (1 : ℝ)) 0 = -1 / 2 := by
  norm_num [rlStepCode, rlStep, backproj, fwd, colSum]

/-- The demo noise `(poisson(25) - psf_w) / 255` with `psf_w = 16`
(`simulate_demo_variable_psf.py:69`) makes a pixel negative wherever the blurred value is below
`16/255` and the Poisson draw is `0`. -/
theorem demo_noise_negative (blur : ℝ) (h : blur < 16 / 255) : blur + (0 - 16) / 255 < 0 := by
  linarith

end JrlImputeClaims

end
