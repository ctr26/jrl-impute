# Scratchpad — requests and decisions

> Running log of what was asked and what was decided. Newest last.

## 2026 session `claude/go-a4p74k`

- **Request**: "go". No linked issue or PR, and the branch matched `master` at `6c5a51d`, "Attempt with real data".
- **Options offered**: revive + document / docs only / refactor into a package / continue real-data work.
- **Decision**: **Revive + document**.
  - Get the code running on current libraries.
  - Add requirements, a README, a method write-up and diagrams.
  - Make `simulate_demo.py` run end-to-end.
  - Leave the research direction as it is.
- **Judgement calls made while reviving**. Each is flagged in the docs.
  - Impute in **patch space** with voxel coordinates, not in pixel-space `H`. Reason: fully missing rows all get the same value — see the proposition in [method.md](method.md#why-impute-in-patch-space-not-pixel-space).
  - The forward operator is `Hᵀ`, not `H`.
  - RL normalisation is `Aᵀ1`, not `Aᵀ1 + 1`. Reason: the `+1` halves the output — see [richardson_lucy.md](richardson_lucy.md#lemma-2--the-old-aᵀ1--1-normalisation-shrinks-the-solution).
  - Default image is 64×64 (`--scale 8`), so the demo runs in about 10 s. The old dense `H` at `scale=4` was about 2 GB.
  - Legacy scripts got import fixes only. Keras-dependent code was left as is.
- **Open questions for Craig**:
  - Real bead data: where does it live now? The paths in `airy_get_psf.py` point at `~/+projects/2019_jrl/...`.
  - Next step: try better spatial regressors on the simulated data, or port the patch-space pipeline to the bead z-stacks?
