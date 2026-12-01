# jrl-impute

Spatially varying Richardson–Lucy deconvolution in which the PSF is **measured at a few beads** and
**imputed everywhere else**.

```mermaid
flowchart LR
  A["object x"] --> B["forward model H<br/>column v = PSF at v"]
  B --> C["image b ~ Poisson(Hx)"]
  D["beads: PSF at a few positions"] --> E["impute PSF field<br/>knn · poly · iterative · mean"]
  E --> F["estimated H"]
  C --> G["Richardson–Lucy"]
  F --> G
  G --> H2["x̂"]
```

## Layout

| Path | What |
|---|---|
| [`jrl_impute.py`](jrl_impute.py) | **Maintained pipeline**, a single self-contained module: PSF model → sparse `H` → bead mask → imputation → RL → demo CLI |
| [`tests/`](tests/test_pipeline.py) | `pytest -q` (~1 s): forward-model correctness, RL, imputers, end-to-end ranking |
| [`proofs/psf_field_proofs.py`](proofs/psf_field_proofs.py) | Gist-style numerical checks of every result in `docs/PROOFS.md` |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Literature and a principled design: PSF-field models, blind deconvolution, STED/SIM |
| [`docs/PROOFS.md`](docs/PROOFS.md) | Proofs: smoothness of coefficients, PCA optimality, interpolation bounds, identifiability |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | E1–E5 results (simulated + public benchmarks), each runnable with `uv run experiments/...` |
| [`experiments/`](experiments) + [`results/`](results) | Experiment scripts (`uv` project) and their committed outputs |
| [`docs/scratchpad.md`](docs/scratchpad.md) | Log of the research framing and questions |
| `simulate_demo*.py`, `richardson_lucy.py`, `nn_model.py`, `airy_get_psf.py`, `notebooks/` | **Legacy** exploration (2019–2021). Imports patched for current numpy/scipy/sklearn; keras scripts still need keras 2 |

## Quick start

```bash
pip install -r requirements.txt
pytest -q
python jrl_impute.py --plot demo.png          # 64×64, 100 beads, ~4 s
python proofs/psf_field_proofs.py             # verifies docs/PROOFS.md, ~6 s
```

Demo output (seed 0, 64×64, 9×9 PSFs, 100 of 4096 PSFs known, 200 photons):

| run | SSIM | NRMSE | PSF error on imputed pixels |
|---|---|---|---|
| blurred | 0.604 | 0.254 | |
| RL, true H | 0.729 | 0.187 | 0 |
| RL, **knn**-imputed H | **0.727** | **0.191** | 0.067 |
| RL, poly-imputed H | 0.715 | 0.200 | 0.104 |
| RL, iterative-imputed H | 0.691 | 0.221 | 0.302 |
| RL, mean PSF (spatially invariant) | 0.691 | 0.221 | 0.302 |

- Spatial imputation recovers almost all of the gap between a spatially invariant PSF and the true field.
- `IterativeImputer` (the original approach) reduces to the mean PSF here. Each PSF pixel gets regressed on other, mean-filled pixels, and a radially symmetric field has no linear trend in position for it to use.

## Known issue fixed

The legacy scripts store the point response of pixel `i` in **row** `i`, which builds `Hᵀ`, not `H`.
The two agree only for a single symmetric PSF. `jrl_impute.forward_matrix` builds columns, and
`tests/test_pipeline.py::test_varying_forward_matrix_columns_are_point_responses` guards it.
The legacy lines carry an `NB:` comment.

## Experiments (public benchmarks + simulations)

Run with `uv sync` then `uv run experiments/<name>.py`. Full write-up: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

| # | What | Headline |
|---|---|---|
| E1 | PSF-field recovery, simulated beads | Physics 30–50× better when the model is right; physics + GP-residual hybrid best when it is wrong (≤ 2×) |
| E2 | Spatially varying RL on `cells3d` | Hybrid within 1.2 dB of the oracle vs 6.4 dB for an invariant PSF (10⁴ photons); rank-1 product-convolution diverges |
| E3 | **Blind**, defocus triplet, no beads | 5.8% field error (vs 5.1% from 32 beads); fails without diversity |
| E4 | **WaveDiff Euclid-like benchmark** (public) | Reproduces published PSFEx (9.1% vs 9.5%); PCA+GP 4.2% beats published RCA/MCCD; WaveDiff 0.86% still ~5× better |
| E5 | **Real widefield beads** (localize-psf, Zenodo) | Hybrid lowest error from 16 beads (5–13% below best baseline); measured focus field is tilt + curvature to 11 nm; the twin ambiguity appears exactly |

## Where this is going

See [`docs/RESEARCH.md`](docs/RESEARCH.md) §4–7. In short:

- **Represent the PSF field physically:** Zernike coefficients with low-order (Hopkins/NAT) field dependence, plus a GP residual.
- **Run the operator as a product-convolution,** `Σ e_i ⊛ (c_i·x)`, with rank chosen by the SVD tail. Too low a rank is harmful (E2).
- **Use defocus diversity** to make blind estimation identifiable (PROOFS T6, E3).
- **Open items:**
  - E4b: a physics model on the WaveDiff data (polychromatic, obscured pupil).
  - Multi-start physics fits on real data.
  - STED/SIM forward models.
