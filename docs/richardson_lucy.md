# Richardson–Lucy with a matrix operator

> Atomic note for `richardson_lucy.py::matrix_reconstruction`. Covers the update rule, flux conservation, and why the normalisation must be `Aᵀ1` and not the earlier `Aᵀ1 + 1`.

## Setup

- **Forward model**: `b ≈ A x`, with `A ∈ ℝ₊^{nrays × nvoxels}`, `x ≥ 0` the object and `b ≥ 0` the measured image.
  - In `simulate_demo.py`, `A = Hᵀ`, where row *i* of `H` is the PSF footprint of voxel *i* (see [method.md](method.md)).
- **Noise model**: `b ~ Poisson(A x + β) + 𝒩(0, σ²)`. RestoreTools handles this by shifting:
  - `b ← b + σ²`
  - `c = A x + β + σ²`
- **Column sums**: `n = Aᵀ1`. Entry `n_j` is the fraction of voxel *j*'s light that reaches the detector.
  - `n_j = 1` for a normalised PSF away from the image border.

## Update rule

$$
x^{(k+1)} = \frac{x^{(k)}}{n} \odot A^\top\!\left(\frac{b}{c^{(k)}}\right), \qquad c^{(k)} = A x^{(k)} + \beta + \sigma^2
$$

- This is EM for the Poisson likelihood (Richardson 1972, Lucy 1974, Shepp–Vardi 1982).
- It keeps `x ≥ 0` automatically when `x⁽⁰⁾ > 0`.
- *Implementation guards*: `n` and `c` are floored at machine `eps`, so voxels that no ray sees, and pixels the model predicts as zero, don't divide by zero.

## Lemma 1 — flux conservation (β = σ² = 0)

**Claim.** Every iterate predicts the measured total flux: `1ᵀ A x⁽ᵏ⁺¹⁾ = 1ᵀ b`.

**Proof.**

$$
1^\top A x' = n^\top x' = \sum_j n_j \frac{x_j}{n_j}\big[A^\top(b/Ax)\big]_j = x^\top A^\top (b/Ax) = (Ax)^\top (b/Ax) = 1^\top b. \quad\blacksquare
$$

## Lemma 2 — the old `Aᵀ1 + 1` normalisation shrinks the solution

The pre-revival code divided by `n + 1`. That `+1` is negligible whenever `n_j ≫ 1`. That is presumably why it was harmless in the light-field code this was ported from, though that is unverified. For a normalised microscope PSF, `n_j ≈ 1`.

**Claim.** Assume `A x̂ = b` has a positive solution `x̂` and `n = Aᵀ1 = γ·1`. Then the iteration `x' = x ⊙ Aᵀ(b/Ax) / (n + 1)` has the fixed point `x* = γ/(γ+1) · x̂`. For a normalised PSF (`γ = 1`), that is **`x̂ / 2`**.

**Proof.** Put `x* = s x̂`, with `s > 0`. Then:

- `b / A x* = b / (s b) = (1/s)·1`
- `Aᵀ(1/s · 1) = n/s = (γ/s)·1`

The fixed-point condition `Aᵀ(b/Ax*) = n + 1` therefore reads `γ/s = γ + 1`, which gives `s = γ/(γ+1)`. ∎

**Convergence, not just a fixed point.**

- The `+1` iteration is the EM/MM update for the penalised Poisson log-likelihood `ℓ(x) = Σ_i b_i log(Ax)_i − nᵀx − 1ᵀx`. This `ℓ` is concave.
- Its KKT condition at an interior maximiser is `Aᵀ(b/Ax) = n + 1`. The computation above shows `s·x̂` satisfies it.
- EM increases `ℓ` monotonically, so from a positive start the iterates converge to that maximiser (Shepp–Vardi argument).
- Uniqueness: when `A` has full column rank, `s·x̂` is the unique maximiser.

**Corollary (flux).** The same telescoping as Lemma 1 gives `Σ_j (n_j+1) x'_j = 1ᵀ b`. So the predicted flux `nᵀx'` sits strictly below `1ᵀb` whenever `x' ≠ 0`.

### Numerical check

- Self-contained, gist-style script.
- Also pinned by `tests/test_core.py::test_rl_recovers_intensity_scale`.

```python
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

rng = np.random.default_rng(0); n = 200
A = sp.diags([0.25, 0.5, 0.25], [-1, 0, 1], shape=(n, n)).tocsr()   # column sums ~1
x_true = rng.uniform(1, 2, n); b = A @ x_true

def rl(plus_one, iters=2000):
    L = aslinearoperator(A); x = L.rmatvec(b)
    norm = L.rmatvec(np.ones(n)) + (1 if plus_one else 0)
    for _ in range(iters):
        x = x * L.rmatvec(b / L.matvec(x)) / norm
    return x

for plus_one in (True, False):
    print(plus_one, (rl(plus_one) / x_true)[5:-5].mean().round(4))
# True  0.5023   <- old behaviour: half intensity
# False 1.0055   <- fixed
```

## Other changes to the solver

| Change | Why |
|---|---|
| `x0 != None` → `x0 is not None` | Comparing an array with `!=` gives an element-wise result, so `if` raised. |
| `np.matrix` / `scipy.matrix` → 1-D `ndarray` | `scipy.matrix` was removed; 1-D arrays avoid shape surprises. |
| `aslinearoperator(A)` inside the solver | Callers can pass a dense array, a sparse matrix or a `LinearOperator`. |
| `verbose=` flag | Silences per-iteration prints in tests and sweeps. |

## References

- W. H. Richardson, *J. Opt. Soc. Am.* **62**, 55–59 (1972).
- L. B. Lucy, *Astron. J.* **79**, 745–754 (1974).
- L. A. Shepp & Y. Vardi, *IEEE Trans. Med. Imaging* **1**, 113–122 (1982). The EM derivation.
- J. Nagy, RestoreTools (MATLAB). The source of the port.
