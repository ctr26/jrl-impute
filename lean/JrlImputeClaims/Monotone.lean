import JrlImputeClaims.RichardsonLucy

/-!
# Likelihood ascent and a provably-firing stopping rule for generalised RL

For `A ≥ 0`, `b ≥ 0`, background `β ≥ 0` and any normaliser `d > 0`, the step
`x' = x ⊙ Aᵀ(b / (A x + β)) / d` never decreases
`Φ_{d,β}(x) = Σ_i b_i log((A x)_i + β_i) − Σ_j d_j x_j` (`PhiB_rlStepB_ge`). With `d ≥ colSum A`,
`Φ` is bounded by `Σ_i (b_i log b_i − b_i + β_i)` (`PhiB_le`), so the test
`Φ(x_{k+1}) − Φ(x_k) < tol` fires within an explicit number of iterations (`rlB_stop_fires`,
`rlCode_stop_fires`). `d = colSum A` is textbook RL; `d = colSum A + 1` is the code
(`richardson_lucy.py:98`), i.e. EM for an L1-penalised (λ = 1) Poisson likelihood.
-/

noncomputable section

namespace JrlImputeClaims

open Finset Real

/-- Key inequality (concavity of `log`, unnormalised Jensen with an extra fixed mass `β`). -/
theorem log_sum_ineq {ι : Type*} (s : Finset ι) (a r : ι → ℝ) (β : ℝ)
    (ha : ∀ j ∈ s, 0 ≤ a j) (hβ : 0 ≤ β) (hC : 0 < ∑ j ∈ s, a j + β)
    (hr : ∀ j ∈ s, a j ≠ 0 → 0 < r j) :
    ∑ j ∈ s, a j * log (r j) ≤
      (∑ j ∈ s, a j + β) * (log (∑ j ∈ s, a j * r j + β) - log (∑ j ∈ s, a j + β)) := by
  set C := ∑ j ∈ s, a j + β with hCdef
  set S := ∑ j ∈ s, a j * r j + β with hSdef
  have har : ∀ j ∈ s, 0 ≤ a j * r j := fun j hj => by
    by_cases h : a j = 0
    · rw [h, zero_mul]
    · exact mul_nonneg (ha j hj) (hr j hj h).le
  have hS : 0 < S := by
    by_contra hcon
    push Not at hcon
    have hsum0 : 0 ≤ ∑ j ∈ s, a j * r j := Finset.sum_nonneg har
    have hβ0 : β = 0 := by linarith
    have hs0 : ∑ j ∈ s, a j * r j = 0 := by linarith
    rw [Finset.sum_eq_zero_iff_of_nonneg har] at hs0
    have ha0 : ∀ j ∈ s, a j = 0 := fun j hj => by
      by_contra h
      have := mul_pos (lt_of_le_of_ne (ha j hj) (Ne.symm h)) (hr j hj h)
      rw [hs0 j hj] at this
      exact lt_irrefl _ this
    have : C = 0 := by rw [hCdef, Finset.sum_eq_zero ha0, hβ0]; simp
    linarith
  set R := S / C with hRdef
  have hR : 0 < R := div_pos hS hC
  have hterm : ∀ j ∈ s, a j * log (r j) ≤ a j * (log R + r j / R - 1) := fun j hj => by
    by_cases h : a j = 0
    · rw [h]; simp
    · have hrj := hr j hj h
      have h1 : log (r j / R) ≤ r j / R - 1 := log_le_sub_one_of_pos (div_pos hrj hR)
      rw [log_div hrj.ne' hR.ne'] at h1
      have := mul_le_mul_of_nonneg_left (show log (r j) ≤ log R + r j / R - 1 by linarith)
        (ha j hj)
      exact this
  have hβterm : 0 ≤ β * (log R + 1 / R - 1) := by
    have h1 : log R⁻¹ ≤ R⁻¹ - 1 := log_le_sub_one_of_pos (inv_pos.mpr hR)
    rw [log_inv] at h1
    apply mul_nonneg hβ
    rw [one_div]; linarith
  have hsum := Finset.sum_le_sum hterm
  have hexp : ∑ j ∈ s, a j * (log R + r j / R - 1)
      = (∑ j ∈ s, a j) * log R + (∑ j ∈ s, a j * r j) / R - ∑ j ∈ s, a j := by
    rw [Finset.sum_mul, Finset.sum_div, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hexp] at hsum
  have hSR : S / R = C := by
    rw [hRdef]; field_simp
  have hlogR : log R = log S - log C := log_div hS.ne' hC.ne'
  have key : (∑ j ∈ s, a j) * log R + (∑ j ∈ s, a j * r j) / R - ∑ j ∈ s, a j
      + β * (log R + 1 / R - 1) = C * log R + S / R - C := by
    rw [hCdef, hSdef]; ring
  rw [hSR] at key
  rw [← hlogR]
  linarith

/-- Generalised KL term: `q (r log r - r + 1) ≥ 0` for `q ≥ 0`, `r ≥ 0`. -/
theorem gkl_nonneg (q r : ℝ) (hq : 0 ≤ q) (hr : 0 ≤ r) : 0 ≤ q * (r * log r - r + 1) := by
  apply mul_nonneg hq
  rcases hr.lt_or_eq with hr | hr
  · have h1 : log r⁻¹ ≤ r⁻¹ - 1 := log_le_sub_one_of_pos (inv_pos.mpr hr)
    rw [log_inv] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hr.le
    rw [mul_sub, mul_inv_cancel₀ hr.ne', mul_one] at h2
    nlinarith
  · rw [← hr]; simp

variable {m n : Type*} [Fintype m] [Fintype n]

/-- Forward model with additive background: `c = A x + β` (`richardson_lucy.py:100`,
`β = beta + sigmaSq`, here allowed to vary per ray). -/
def fwdB (A : Matrix m n ℝ) (β : m → ℝ) (x : n → ℝ) (i : m) : ℝ := fwd A x i + β i

/-- `A.rmatvec(b / c)` with `c = A x + β` (`:112`). -/
def backprojB (A : Matrix m n ℝ) (β : m → ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  ∑ i, A i j * (b i / fwdB A β x i)

/-- Generalised RL step with background `β` and arbitrary normaliser `d` (`:113`). -/
def rlStepB (d : n → ℝ) (A : Matrix m n ℝ) (β : m → ℝ) (b : m → ℝ) (x : n → ℝ) (j : n) : ℝ :=
  x j * backprojB A β b x j / d j

/-- Objective `Φ_{d,β}(x) = Σ_i b_i log((A x)_i + β_i) − Σ_j d_j x_j`: the Poisson
log-likelihood (up to a constant) minus the penalty `Σ_j (d_j − colSum_j) x_j`. -/
def PhiB (d : n → ℝ) (A : Matrix m n ℝ) (β : m → ℝ) (b : m → ℝ) (x : n → ℝ) : ℝ :=
  ∑ i, b i * log (fwdB A β x i) - ∑ j, d j * x j

/-- Objective without background: `Φ_d(x) = Σ_i b_i log((A x)_i) − Σ_j d_j x_j`. -/
def Phi (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ) : ℝ :=
  ∑ i, b i * log (fwd A x i) - ∑ j, d j * x j

omit [Fintype m] in
theorem fwdB_zero (A : Matrix m n ℝ) (x : n → ℝ) : fwdB A 0 x = fwd A x := by
  funext i; simp [fwdB]

theorem rlStepB_zero (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) :
    rlStepB d A 0 b = rlStep d A b := by
  funext x j; simp [rlStepB, rlStep, backprojB, backproj, fwdB_zero]

theorem PhiB_zero (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) : PhiB d A 0 b = Phi d A b := by
  funext x; simp [PhiB, Phi, fwdB_zero]

/-- **EM / likelihood ascent for generalised RL (with background).**
For `A ≥ 0`, `b ≥ 0`, `β ≥ 0`, `x > 0`, `A x + β > 0` and ANY positive normaliser `d`,
one RL step does not decrease `Φ_{d,β}`. In fact the gain is at least the generalised KL
divergence `Σ_j d_j x_j (r_j log r_j − r_j + 1)` with `r_j = x'_j / x_j`.

Code change: log `Phi(x) = b·log(A x + beta + sigmaSq) − normalization·x` every iteration
(one extra `log` and two dot products; `A x` is already computed) and `assert Phi(x) >=
Phi(x_prev) - fp_tol` as a correctness check of the update. -/
theorem PhiB_rlStepB_ge (d : n → ℝ) (A : Matrix m n ℝ) (β b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hβ : ∀ i, 0 ≤ β i)
    (hx : ∀ j, 0 < x j) (hc : ∀ i, 0 < fwdB A β x i) (hd : ∀ j, 0 < d j) :
    PhiB d A β b x ≤ PhiB d A β b (rlStepB d A β b x) := by
  set v := backprojB A β b x with hvdef
  set r : n → ℝ := fun j => v j / d j with hrdef
  set c := fwdB A β x with hcdef
  have hv : ∀ j, 0 ≤ v j := fun j =>
    Finset.sum_nonneg fun i _ => mul_nonneg (hA i j) (div_nonneg (hb i) (hc i).le)
  have hr0 : ∀ j, 0 ≤ r j := fun j => div_nonneg (hv j) (hd j).le
  have hx' : rlStepB d A β b x = fun j => x j * r j := by
    funext j; simp only [rlStepB, hrdef, hvdef, mul_div_assoc]
  have hc' : ∀ i, fwdB A β (rlStepB d A β b x) i = ∑ j, (A i j * x j) * r j + β i := by
    intro i; rw [hx']; unfold fwdB fwd
    congr 1; exact Finset.sum_congr rfl fun j _ => by ring
  have hcx : ∀ i, c i = ∑ j, A i j * x j + β i := fun i => rfl
  -- per-row inequality
  have hrow : ∀ i, b i / c i * ∑ j, (A i j * x j) * log (r j)
      ≤ b i * (log (fwdB A β (rlStepB d A β b x) i) - log (c i)) := by
    intro i
    rcases (hb i).lt_or_eq with hbi | hbi
    · have hpos : ∀ j ∈ (Finset.univ : Finset n), A i j * x j ≠ 0 → 0 < r j := by
        intro j _ hne
        have hAij : 0 < A i j := by
          rcases (hA i j).lt_or_eq with h | h
          · exact h
          · rw [← h, zero_mul] at hne; exact absurd rfl hne
        have hle : A i j * (b i / c i) ≤ v j :=
          Finset.single_le_sum (f := fun i => A i j * (b i / c i))
            (fun i _ => mul_nonneg (hA i j) (div_nonneg (hb i) (hc i).le)) (Finset.mem_univ i)
        have : 0 < A i j * (b i / c i) := mul_pos hAij (div_pos hbi (hc i))
        exact div_pos (by linarith) (hd j)
      have key := log_sum_ineq Finset.univ (fun j => A i j * x j) r (β i)
        (fun j _ => mul_nonneg (hA i j) (hx j).le) (hβ i) (by rw [← hcx]; exact hc i) hpos
      rw [← hcx, ← hc'] at key
      have := mul_le_mul_of_nonneg_left key (div_nonneg (hb i) (hc i).le)
      calc b i / c i * ∑ j, (A i j * x j) * log (r j)
          ≤ b i / c i * (c i * (log (fwdB A β (rlStepB d A β b x) i) - log (c i))) := this
        _ = b i * (log (fwdB A β (rlStepB d A β b x) i) - log (c i)) := by
          have := (hc i).ne'
          field_simp
    · rw [← hbi]; simp
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hrow i
  -- swap sums on the left
  have hswap : ∑ i, b i / c i * ∑ j, (A i j * x j) * log (r j)
      = ∑ j, d j * x j * r j * log (r j) := by
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hdr : d j * r j = v j := by
      rw [hrdef]; field_simp [(hd j).ne']
    have : ∑ i, b i / c i * (A i j * x j * log (r j)) = x j * log (r j) * v j := by
      rw [hvdef, backprojB, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [← hcdef]; ring
    rw [this, ← hdr]; ring
  rw [hswap] at hsum
  -- assemble
  have hgkl : 0 ≤ ∑ j, d j * x j * (r j * log (r j) - r j + 1) :=
    Finset.sum_nonneg fun j _ => gkl_nonneg _ _ (mul_nonneg (hd j).le (hx j).le) (hr0 j)
  have hexp : ∑ j, d j * x j * (r j * log (r j) - r j + 1)
      = ∑ j, d j * x j * r j * log (r j) - ∑ j, d j * (x j * r j) + ∑ j, d j * x j := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hdiff : ∑ i, b i * (log (fwdB A β (rlStepB d A β b x) i) - log (c i))
      = ∑ i, b i * log (fwdB A β (rlStepB d A β b x) i) - ∑ i, b i * log (c i) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  unfold PhiB
  rw [hx'] at hdiff hsum ⊢
  rw [hdiff] at hsum
  simp only at hsum ⊢
  linarith

/-- `Φ_d` (no background) is non-decreasing along the generalised RL step `rlStep d`,
for any positive normaliser `d` (textbook `d = colSum A`, code `d = colSum A + 1`). -/
theorem Phi_rlStep_ge (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hx : ∀ j, 0 < x j) (hAx : ∀ i, 0 < fwd A x i) (hd : ∀ j, 0 < d j) :
    Phi d A b x ≤ Phi d A b (rlStep d A b x) := by
  have h := PhiB_rlStepB_ge d A 0 b x hA hb (fun _ => le_refl 0) hx
    (by rw [fwdB_zero]; exact hAx) hd
  rwa [PhiB_zero, rlStepB_zero] at h

/-- The code's step (`richardson_lucy.py:113`, normaliser `Aᵀ1 + 1`, `beta = sigmaSq = 0`)
monotonically increases the L1-penalised Poisson log-likelihood
`Σ_i b_i log (A x)_i − Σ_j (colSum_j + 1) x_j` (penalty weight `λ = 1`).

Code change: the loop is EM for this penalised objective; computing
`Phi = b·log(Ax) − normalization·x` (with `Ax` already available at `:114`) gives a
monotone progress measure to print next to `Rnrm`. -/
theorem Phi_rlStepCode_ge (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hx : ∀ j, 0 < x j) (hAx : ∀ i, 0 < fwd A x i) :
    Phi (fun j => colSum A j + 1) A b x ≤ Phi (fun j => colSum A j + 1) A b (rlStepCode A b x) :=
  Phi_rlStep_ge _ A b x hA hb hx hAx fun j => by
    have : 0 ≤ colSum A j := Finset.sum_nonneg fun i _ => hA i j
    linarith

/-- `b log t − t ≤ b log b − b` for `t > 0`, `b ≥ 0`. -/
theorem mul_log_sub_le (b t : ℝ) (hb : 0 ≤ b) (ht : 0 < t) :
    b * log t - t ≤ b * log b - b := by
  rcases hb.lt_or_eq with hb | hb
  · have h1 : log (t / b) ≤ t / b - 1 := log_le_sub_one_of_pos (div_pos ht hb)
    rw [log_div ht.ne' hb.ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hb.le
    rw [mul_sub, mul_sub, mul_div_cancel₀ _ hb.ne', mul_one] at h2
    linarith
  · rw [← hb]; simp; linarith

/-- **Upper bound.** If `d ≥ colSum A` and `x ≥ 0` with `A x + β > 0`, then
`Φ_{d,β}(x) ≤ Σ_i (b_i log b_i − b_i + β_i)`.

Code change: this constant `Phi_max = sum(b*log(b) - b + beta + sigmaSq)` (with `0 log 0 = 0`)
is computable before the loop; `Phi_max − Phi(x)` is a certified bound on the remaining
possible objective gain and can be printed / used as a stopping test. -/
theorem PhiB_le (d : n → ℝ) (A : Matrix m n ℝ) (β b : m → ℝ) (x : n → ℝ)
    (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j) (hd : ∀ j, colSum A j ≤ d j)
    (hc : ∀ i, 0 < fwdB A β x i) :
    PhiB d A β b x ≤ ∑ i, (b i * log (b i) - b i + β i) := by
  have h1 : ∑ i, fwd A x i ≤ ∑ j, d j * x j := by
    rw [sum_fwd]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hd j) (hx j)
  have h2 : ∑ i, (b i * log (fwdB A β x i) - fwdB A β x i) ≤ ∑ i, (b i * log (b i) - b i) :=
    Finset.sum_le_sum fun i _ => mul_log_sub_le _ _ (hb i) (hc i)
  have h3 : ∑ i, fwdB A β x i = ∑ i, fwd A x i + ∑ i, β i := by
    unfold fwdB; rw [Finset.sum_add_distrib]
  rw [Finset.sum_sub_distrib, h3] at h2
  have h4 : ∑ i, (b i * log (b i) - b i + β i) = ∑ i, (b i * log (b i) - b i) + ∑ i, β i :=
    Finset.sum_add_distrib
  unfold PhiB
  linarith

/-- Upper bound without background: `Φ_d(x) ≤ Σ_i (b_i log b_i − b_i)` for `d ≥ colSum A`. -/
theorem Phi_le (d : n → ℝ) (A : Matrix m n ℝ) (b : m → ℝ) (x : n → ℝ)
    (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 ≤ x j) (hd : ∀ j, colSum A j ≤ d j)
    (hAx : ∀ i, 0 < fwd A x i) :
    Phi d A b x ≤ ∑ i, (b i * log (b i) - b i) := by
  have h := PhiB_le d A 0 b x hb hx hd (by rw [fwdB_zero]; exact hAx)
  rw [PhiB_zero] at h
  simpa using h

/-- **Abstract stopping rule.** A real sequence bounded above by `C` has, for every `ε > 0`,
an index `k ≤ ⌈(C − f 0)/ε⌉₊` with `f (k+1) − f k < ε`. (No monotonicity needed for
existence; monotonicity makes the increment also `≥ 0`.) -/
theorem exists_small_increment (f : ℕ → ℝ) (C ε : ℝ) (hbd : ∀ k, f k ≤ C) (hε : 0 < ε) :
    ∃ k ≤ ⌈(C - f 0) / ε⌉₊, f (k + 1) - f k < ε := by
  set N := ⌈(C - f 0) / ε⌉₊ with hN
  by_contra hcon
  push Not at hcon
  have hgrow : ∀ k, k ≤ N + 1 → f 0 + k * ε ≤ f k := by
    intro k
    induction k with
    | zero => intro _; simp
    | succ k ih =>
      intro hk
      have h1 := ih (by omega)
      have h2 := hcon k (by omega)
      push_cast
      linarith
  have h1 := hgrow (N + 1) le_rfl
  have h2 : (C - f 0) / ε ≤ (N : ℝ) := Nat.le_ceil _
  have h3 : C - f 0 ≤ (N : ℝ) * ε := by
    rw [div_le_iff₀ hε] at h2; exact h2
  have h4 := hbd (N + 1)
  push_cast at h1
  nlinarith

omit [Fintype m] in
/-- Positivity of the forward model when every ray sees some voxel. -/
theorem fwdB_pos (A : Matrix m n ℝ) (β : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hβ : ∀ i, 0 ≤ β i) (hx : ∀ j, 0 < x j)
    (hrow : ∀ i, ∃ j, 0 < A i j) (i : m) : 0 < fwdB A β x i := by
  obtain ⟨j, hj⟩ := hrow i
  have h1 : A i j * x j ≤ fwd A x i :=
    Finset.single_le_sum (f := fun j => A i j * x j)
      (fun j _ => mul_nonneg (hA i j) (hx j).le) (Finset.mem_univ j)
  have h2 := mul_pos hj (hx j)
  unfold fwdB; linarith [hβ i]

/-- Positivity persists: if every voxel is seen by a ray with positive data, the RL step maps
`x > 0` to `x' > 0`. -/
theorem rlStepB_pos (d : n → ℝ) (A : Matrix m n ℝ) (β b : m → ℝ) (x : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hx : ∀ j, 0 < x j)
    (hc : ∀ i, 0 < fwdB A β x i) (hd : ∀ j, 0 < d j)
    (hcol : ∀ j, ∃ i, 0 < A i j ∧ 0 < b i) (j : n) : 0 < rlStepB d A β b x j := by
  obtain ⟨i, hAi, hbi⟩ := hcol j
  have h1 : A i j * (b i / fwdB A β x i) ≤ backprojB A β b x j :=
    Finset.single_le_sum (f := fun i => A i j * (b i / fwdB A β x i))
      (fun i _ => mul_nonneg (hA i j) (div_nonneg (hb i) (hc i).le)) (Finset.mem_univ i)
  have h2 : 0 < A i j * (b i / fwdB A β x i) := mul_pos hAi (div_pos hbi (hc i))
  exact div_pos (mul_pos (hx j) (by linarith)) (hd j)

/-- All iterates stay positive (hence `A x + β > 0` along the whole run). -/
theorem iterate_pos (d : n → ℝ) (A : Matrix m n ℝ) (β b : m → ℝ) (x0 : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hβ : ∀ i, 0 ≤ β i) (hd : ∀ j, 0 < d j)
    (hrow : ∀ i, ∃ j, 0 < A i j) (hcol : ∀ j, ∃ i, 0 < A i j ∧ 0 < b i)
    (hx0 : ∀ j, 0 < x0 j) (k : ℕ) (j : n) : 0 < (rlStepB d A β b)^[k] x0 j := by
  induction k generalizing j with
  | zero => exact hx0 j
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact rlStepB_pos d A β b _ hA hb ih (fwdB_pos A β _ hA hβ ih hrow) hd hcol j

/-- The objective is monotone along the whole RL run. -/
theorem PhiB_iterate_mono (d : n → ℝ) (A : Matrix m n ℝ) (β b : m → ℝ) (x0 : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hβ : ∀ i, 0 ≤ β i) (hd : ∀ j, 0 < d j)
    (hrow : ∀ i, ∃ j, 0 < A i j) (hcol : ∀ j, ∃ i, 0 < A i j ∧ 0 < b i)
    (hx0 : ∀ j, 0 < x0 j) :
    Monotone fun k => PhiB d A β b ((rlStepB d A β b)^[k] x0) := by
  refine monotone_nat_of_le_succ fun k => ?_
  have hxk := iterate_pos d A β b x0 hA hb hβ hd hrow hcol hx0 k
  show PhiB d A β b _ ≤ PhiB d A β b _
  rw [Function.iterate_succ_apply']
  exact PhiB_rlStepB_ge d A β b _ hA hb hβ hxk (fwdB_pos A β _ hA hβ hxk hrow) hd

/-- **Provably-firing stopping rule for generalised RL (with background).**
Assume `A ≥ 0`, `b ≥ 0`, `β ≥ 0`, `d ≥ colSum A`, every ray sees a voxel
(`∀ i, ∃ j, A_ij > 0`), every voxel is seen by a ray with positive data
(`∀ j, ∃ i, A_ij > 0 ∧ b_i > 0`), and `x0 > 0`. Then for every `tol > 0` there is an iteration
`k ≤ N = ⌈(Σ_i (b_i log b_i − b_i + β_i) − Φ(x0)) / tol⌉₊` at which
`0 ≤ Φ(x_{k+1}) − Φ(x_k) < tol`.

Code change (`richardson_lucy.py:132`): replace `if Rnrm[i] <= Rtol: break` by
`Phi = b·log(Ax + beta + sigmaSq) − normalization·x; if Phi − Phi_prev <= tol: break`.
This test is guaranteed to fire within `N` iterations (computable before the loop from
`Phi_max = sum(b*log b − b + beta + sigmaSq)` and `Phi(x0)`), whereas the `Rnrm` test can
never fire with the `+1` normaliser (see `rlStepCode_residual_lower`). -/
theorem rlB_stop_fires (d : n → ℝ) (A : Matrix m n ℝ) (β b : m → ℝ) (x0 : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i) (hβ : ∀ i, 0 ≤ β i)
    (hdc : ∀ j, colSum A j ≤ d j)
    (hrow : ∀ i, ∃ j, 0 < A i j) (hcol : ∀ j, ∃ i, 0 < A i j ∧ 0 < b i)
    (hx0 : ∀ j, 0 < x0 j) (tol : ℝ) (htol : 0 < tol) :
    ∃ k ≤ ⌈(∑ i, (b i * log (b i) - b i + β i) - PhiB d A β b x0) / tol⌉₊,
      0 ≤ PhiB d A β b ((rlStepB d A β b)^[k + 1] x0) - PhiB d A β b ((rlStepB d A β b)^[k] x0)
      ∧ PhiB d A β b ((rlStepB d A β b)^[k + 1] x0) - PhiB d A β b ((rlStepB d A β b)^[k] x0)
        < tol := by
  have hd : ∀ j, 0 < d j := fun j => by
    obtain ⟨i, hAi, _⟩ := hcol j
    have : A i j ≤ colSum A j :=
      Finset.single_le_sum (f := fun i => A i j) (fun i _ => hA i j) (Finset.mem_univ i)
    linarith [hdc j]
  have hmono := PhiB_iterate_mono d A β b x0 hA hb hβ hd hrow hcol hx0
  obtain ⟨k, hk, hlt⟩ := exists_small_increment
    (fun k => PhiB d A β b ((rlStepB d A β b)^[k] x0)) _ tol
    (fun k => by
      have hxk := iterate_pos d A β b x0 hA hb hβ hd hrow hcol hx0 k
      exact PhiB_le d A β b _ hb (fun j => (hxk j).le) hdc (fwdB_pos A β _ hA hβ hxk hrow))
    htol
  refine ⟨k, by simpa using hk, ?_, hlt⟩
  have := hmono (Nat.le_succ k)
  simp only at this
  linarith

/-- **Stopping rule for the code as written** (`beta = sigmaSq = 0`, normaliser `Aᵀ1 + 1`):
with `Φ(x) = Σ b log(Ax) − Σ (colSum + 1) x`, the test `Φ(x_{k+1}) − Φ(x_k) < tol` fires at some
`k ≤ ⌈(Σ_i (b_i log b_i − b_i) − Φ(x0)) / tol⌉₊`.

Code change: at `:132` replace `if Rnrm[i] <= Rtol: break` by
`Phi = b·log(Ax) − normalization·x; if Phi − Phi_prev <= tol: break`. -/
theorem rlCode_stop_fires (A : Matrix m n ℝ) (b : m → ℝ) (x0 : n → ℝ)
    (hA : ∀ i j, 0 ≤ A i j) (hb : ∀ i, 0 ≤ b i)
    (hrow : ∀ i, ∃ j, 0 < A i j) (hcol : ∀ j, ∃ i, 0 < A i j ∧ 0 < b i)
    (hx0 : ∀ j, 0 < x0 j) (tol : ℝ) (htol : 0 < tol) :
    ∃ k ≤ ⌈(∑ i, (b i * log (b i) - b i) - Phi (fun j => colSum A j + 1) A b x0) / tol⌉₊,
      0 ≤ Phi (fun j => colSum A j + 1) A b ((rlStepCode A b)^[k + 1] x0)
          - Phi (fun j => colSum A j + 1) A b ((rlStepCode A b)^[k] x0)
      ∧ Phi (fun j => colSum A j + 1) A b ((rlStepCode A b)^[k + 1] x0)
          - Phi (fun j => colSum A j + 1) A b ((rlStepCode A b)^[k] x0) < tol := by
  have h := rlB_stop_fires (fun j => colSum A j + 1) A 0 b x0 hA hb (fun _ => le_refl 0)
    (fun j => by linarith) hrow hcol hx0 tol htol
  have hs : rlStepCode A b = rlStepB (fun j => colSum A j + 1) A 0 b := by
    rw [rlStepB_zero]; rfl
  rw [hs]
  simpa [PhiB_zero] using h

end JrlImputeClaims

end
