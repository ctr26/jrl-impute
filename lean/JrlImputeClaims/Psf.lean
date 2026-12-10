import Mathlib

/-!
# PSF helpers

* `airy_get_psf.py:111-134` `cropND`: `l = centre - floor(w/2)`, `r = centre + ceil(w/2)`,
  then `img[l:r]`. Python slicing turns a negative `l` into `l + dim` (clipped at 0) and clips
  both ends at `dim`. Integer `/` in Lean on `ℤ` is floor division for a positive divisor, and
  `ceil(w/2) = (w + 1) / 2`.
* `simulate_demo.py:48` box PSF `np.ones((k,k)) / k**2`.
-/

noncomputable section

namespace JrlImputeClaims

/-- Python's normalisation of a slice bound on an axis of length `dim`. -/
def pyIdx (dim k : ℤ) : ℤ := if k < 0 then max 0 (k + dim) else min k dim

/-- Length of `img[l:r]` on an axis of length `dim`. -/
def sliceLen (dim l r : ℤ) : ℤ := max 0 (pyIdx dim r - pyIdx dim l)

/-- `r - l = w` always: the window is the right width before slicing. -/
theorem crop_bounds_width (c w : ℤ) (_hw : 0 ≤ w) : (c + (w + 1) / 2) - (c - w / 2) = w := by
  omega

/-- J5: with `0 ≤ centre` and the right edge inside the image, the crop has length `w`
iff `centre ≥ ⌊w/2⌋`. Otherwise `l < 0` wraps around and the crop is shorter (often empty). -/
theorem crop_len_iff (dim c w : ℤ) (hw : 0 < w) (hc : 0 ≤ c) (hr : c + (w + 1) / 2 ≤ dim) :
    sliceLen dim (c - w / 2) (c + (w + 1) / 2) = w ↔ w / 2 ≤ c := by
  unfold sliceLen pyIdx
  split_ifs <;> omega

/-- J6: the box PSF `ones((k,k)) / k^2` sums to 1. -/
theorem box_psf_sum (k : ℕ) (hk : 0 < k) :
    ∑ _i : Fin k, ∑ _j : Fin k, (1 : ℝ) / (k : ℝ) ^ 2 = 1 := by
  have hk' : (k : ℝ) ≠ 0 := by positivity
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

end JrlImputeClaims

end
