import Mathlib

/-!
# PSF helpers

* `airy_get_psf.py:111-134` `cropND`: `l = centre - floor(w/2)`, `r = centre + ceil(w/2)`,
  then `img[l:r]`. Python slicing turns a negative `l` into `l + dim` (clipped at 0) and clips
  both ends at `dim`. Integer `/` in Lean on `ℤ` is floor division for a positive divisor, and
  `ceil(w/2) = (w + 1) / 2`.
  `crop_len_iff` assumes an integer centre. In the code the centre comes from
  `ndimage.center_of_mass` (`:90`), a float, and `.astype(int)` truncates toward zero; for a
  non-negative left edge this changes nothing (`crop_float_width`), but for a negative one the
  width shrinks (`crop_float_example`: `c = 5.5`, `w = 40` gives width 39).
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

/-- `ndarray.astype(int)` on a float: truncation toward zero. -/
def pyTrunc (x : ℝ) : ℤ := if 0 ≤ x then ⌊x⌋ else ⌈x⌉

/-- Float centre `c` with a non-negative left edge: the truncated bounds still differ by `w`. -/
theorem crop_float_width (c : ℝ) (w : ℤ) (hw : 0 ≤ w) (hl : (((w / 2 : ℤ)) : ℝ) ≤ c) :
    pyTrunc (c + (((w + 1) / 2 : ℤ) : ℝ)) - pyTrunc (c - (((w / 2 : ℤ)) : ℝ)) = w := by
  have h1 : (0 : ℝ) ≤ (((w + 1) / 2 : ℤ) : ℝ) := by exact_mod_cast (by omega : (0 : ℤ) ≤ (w + 1) / 2)
  have h2 : (0 : ℝ) ≤ (((w / 2 : ℤ)) : ℝ) := by exact_mod_cast (by omega : (0 : ℤ) ≤ w / 2)
  have hf1 := Int.floor_le c
  have hf2 := Int.lt_floor_add_one c
  have e1 : ⌊c + (((w + 1) / 2 : ℤ) : ℝ)⌋ = ⌊c⌋ + (w + 1) / 2 := by
    rw [Int.floor_eq_iff]; push_cast; constructor <;> linarith
  have e2 : ⌊c - (((w / 2 : ℤ)) : ℝ)⌋ = ⌊c⌋ - w / 2 := by
    rw [Int.floor_eq_iff]; push_cast; constructor <;> linarith
  unfold pyTrunc
  rw [if_pos (by linarith), if_pos (by linarith), e1, e2]
  omega

/-- Float centre `c = 5.5`, `w = 40` (the default `x`/`y` window of `cropNDv`): the bounds are
`trunc(-14.5) = -14` and `trunc(25.5) = 25`, width 39. -/
theorem crop_float_example : pyTrunc (11 / 2 + 20) - pyTrunc (11 / 2 - 20) = 39 := by
  have h1 : pyTrunc (11 / 2 + 20) = 25 := by
    unfold pyTrunc
    rw [if_pos (by norm_num), Int.floor_eq_iff]
    norm_num
  have h2 : pyTrunc (11 / 2 - 20) = -14 := by
    unfold pyTrunc
    rw [if_neg (by norm_num), Int.ceil_eq_iff]
    norm_num
  rw [h1, h2]
  norm_num

/-- J6: the box PSF `ones((k,k)) / k^2` sums to 1. -/
theorem box_psf_sum (k : ℕ) (hk : 0 < k) :
    ∑ _i : Fin k, ∑ _j : Fin k, (1 : ℝ) / (k : ℝ) ^ 2 = 1 := by
  have hk' : (k : ℝ) ≠ 0 := by positivity
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

end JrlImputeClaims

end
