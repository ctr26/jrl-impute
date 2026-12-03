#!/usr/bin/env python3
"""E5-sim: held-out bead prediction on SIMULATED widefield beads (E5 protocol, known truth).

Same protocol, optics, estimators and metric as ``e5_real_beads.py``, but the bead
windows are simulated, so no download is needed and the error against the
noise-free truth can be reported as well.

Simulation (assumptions, chosen to resemble the localize-psf data that E5 targets)
* Optics: NA 1.3, lambda 0.515 um, n 1.51, 65 nm pixels, 21 x 21 windows; scalar
  pupil with Zernike modes Noll 2..22; extra Gaussian blur sigma = 1.1 px (bead size,
  pixel integration).
* Field: ``psf_fields.truth_field(kind="decentred")``: Seidel terms plus
  nodal-aberration terms, trefoil, quartic defocus and a smooth random residual on
  every mode, so the truth lies outside both the polynomial and the physics model
  classes.
* Beads: 527 at uniform random field positions (200 held out, 327 pool, as in E5);
  three planes at stage defocus -0.5, 0, +0.5 um; per-bead random sub-pixel position
  (tip/tilt, sd 0.5 rad RMS), log-normal flux (median 6e4 photons, sd 0.4 in log),
  background 100 photons/px; Poisson noise; gain 1.
* Metric: as E5 (relative L2 residual after optimal amplitude, offset and
  sub-pixel shift), against the noisy in-focus window (``rel_err``, comparable to
  E5) and against the noise-free in-focus window (``rel_err_truth``).

    uv run experiments/e5_sim_beads.py            # full run
    uv run experiments/e5_sim_beads.py --quick    # smoke run (~1-2 min)

Outputs: results/e5_sim.csv, results/e5_sim.png, results/e5_sim_summary.md
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import psf_fields as pf  # noqa: E402
import e5_real_beads as e5  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
warnings.filterwarnings("ignore")

K, DZ = e5.K, e5.DZ
N_TEST, N_POOL = 200, 327
BLUR_TRUE = 1.1
FLUX_MEDIAN, FLUX_LOGSD, BG = 6e4, 0.4, 100.0
TILT_SD = 0.5
NP_METHODS = ("mean (invariant)", "nearest bead", "IDW kNN", "poly pixels (PSFEx)",
              "PCA+poly (Jee07)", "PCA+RBF (Gentile13)", "PCA+GP (PIFF-like)")
PHYS = "physics: Zernike field (quadratic) + const higher modes"
HYB = "hybrid: physics + GP residual"


def simulate(seed=0, nb=N_TEST + N_POOL):
    """Return Y (nb, 2), noisy windows W (nb, 3, K, K), noise-free in-focus windows C (nb, K, K)."""
    rng = np.random.default_rng(seed)
    o, v = e5.optics_for_data()
    o.blur_sigma = BLUR_TRUE
    afun = pf.truth_field(o, kind="decentred", level=1.0, seed=seed)
    Y = rng.uniform(-1, 1, (nb, 2))
    A = afun(Y)
    A[:, :2] += rng.normal(0, TILT_SD, (nb, 2))                  # Noll 2, 3: sub-pixel position
    flux = FLUX_MEDIAN * np.exp(rng.normal(0, FLUX_LOGSD, nb))
    clean = np.stack([flux[:, None, None] * o.psf(A + dz * v) + BG
                      for dz in (-2 * DZ, 0.0, 2 * DZ)], 1)       # (nb, 3, K, K)
    W = rng.poisson(clean).astype(float)
    o.blur_sigma = 0.0
    return Y, W, clean[:, 1], afun, o


def plot(df, path, floor=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True)
    for ax, col, title in ((axes[0], "rel_err", "vs noisy held-out bead (as E5)"),
                           (axes[1], "rel_err_truth", "vs noise-free truth")):
        for m in dict.fromkeys(df.method):
            g = df[df.method == m].groupby("train_beads")[col]
            mu, sd = g.mean(), g.std().fillna(0)
            ls = "-" if m.startswith(("physics", "hybrid")) else "--"
            ax.errorbar(mu.index, mu.values, yerr=sd.values, label=m, ls=ls, marker="o",
                        ms=3, capsize=2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("training beads")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
    if floor is not None:
        axes[0].axhline(floor, color="k", lw=0.8, ls=":", label="shot-noise floor")
    axes[0].set_ylabel("mean relative L2 residual")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("E5-sim: held-out bead PSF prediction, simulated widefield beads (NA 1.3)")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    Y, W, C, afun, _ = simulate(args.seed)
    n_test = 60 if args.quick else N_TEST
    ns = (8, 32) if args.quick else (8, 16, 32, 64, 128, N_POOL)
    reps = 1 if args.quick else 3

    # registered, flux-normalised in-focus windows for non-parametric methods (as E5)
    Wf = W[:, 1] - e5.border_bg(W[:, 1])[:, None, None]
    reg = np.stack([e5.register(w)[0] for w in Wf])
    reg /= reg.sum((1, 2), keepdims=True)
    Cf = C                                                       # noise-free; offset handled by the metric

    perm = np.random.default_rng(0).permutation(len(Y))
    test, pool = perm[:n_test], perm[N_TEST:]
    o, v = e5.optics_for_data()
    est = {k: pf.ESTIMATORS[k] for k in NP_METHODS}

    class Beads:
        def __init__(self, idx):
            self.Y, self._p = Y[idx], reg[idx]

        def infocus_psf(self):
            return self._p

    class Grid:
        k = K

    cache = ROOT / "data" / "cache" / f"e5_sim_rows{'_quick' if args.quick else ''}_s{args.seed}.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(cache).to_dict("records") if cache.exists() else []   # resume
    done = {(r["train_beads"], r["rep"]) for r in rows}
    for n in ns:
        for rep in range(reps if n < N_POOL else 1):
            if (n, rep) in done:
                continue
            tr = np.random.default_rng(rep).choice(pool, n, replace=False)
            b = Beads(tr)
            preds = {}
            for name, e in est.items():
                t1 = time.time()
                preds[name] = (e(b, Grid)(Y[test]), time.time() - t1)
            if n <= 128:
                basis = pf.FieldBasis("zq", o, kind="zpoly", zmodes=(4, 5, 6, 7, 8), deg=2,
                                      const_modes=tuple(range(9, 23)))
                t1 = time.time()
                f = e5.fit_with_blur(o, v, basis, Y[tr], W[tr])
                Pm = f.predict(Y[test])
                preds[PHYS] = (Pm, time.time() - t1)
                Mtr = np.stack([e5.register(p)[0] for p in f.predict(Y[tr])])
                Mtr /= Mtr.sum((1, 2), keepdims=True)
                gres = pf.gp_residual(Y[tr], reg[tr] - Mtr)
                Mte = np.stack([e5.register(p)[0] for p in Pm])
                Mte /= Mte.sum((1, 2), keepdims=True)
                preds[HYB] = (Mte + gres(Y[test]), time.time() - t1)
                print(f"    physics fit n={n} rep={rep}: blur sigma={f.sigma} px "
                      f"(true {BLUR_TRUE})", flush=True)
            for name, (Pr, secs) in preds.items():
                e_d = [e5.aligned_error(Pr[i], Wf[j]) for i, j in enumerate(test)]
                e_t = [e5.aligned_error(Pr[i], Cf[j]) for i, j in enumerate(test)]
                rows.append(dict(train_beads=n, rep=rep, method=name,
                                 rel_err=float(np.mean(e_d)), rel_err_median=float(np.median(e_d)),
                                 rel_err_truth=float(np.mean(e_t)), seconds=secs))
            print(f"n={n} rep={rep}: " + ", ".join(f"{r['method'][:18]}={r['rel_err']:.4f}"
                                                   for r in rows[-len(preds):]), flush=True)
            pd.DataFrame(rows).to_csv(cache, index=False)

    # shot-noise floor of the noisy-target metric: ||noise|| / ||signal||, exact here
    floor = float(np.mean([np.linalg.norm(W[j, 1] - C[j]) / np.linalg.norm(C[j] - BG)
                           for j in test]))
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    tag = "_quick" if args.quick else ""
    df.to_csv(OUT / f"e5_sim{tag}.csv", index=False)
    plot(df, OUT / f"e5_sim{tag}.png", floor)
    order = list(dict.fromkeys(df.method))

    def table(col):
        g = df.groupby(["method", "train_beads"])[col]
        return (g.mean().map("{:.4f}".format) + " ± " + g.std().fillna(0).map("{:.4f}".format)
                ).unstack().loc[order].to_markdown()

    txt = ["# E5-sim summary: held-out simulated bead PSFs (widefield, NA 1.3)\n",
           f"{len(Y)} simulated beads ({n_test} held out); decentred truth field; seed {args.seed}; "
           f"{'quick' if args.quick else 'full'} run, {time.time() - t0:.0f} s.\n",
           "Metric: mean relative L2 residual of the in-focus PSF after optimal "
           "amplitude/offset/sub-pixel-shift alignment (lower is better), mean ± std over repeats.\n",
           f"Shot-noise floor of the noisy-target metric (exact, from the simulation): ≈ {floor:.3f}\n",
           "## Against the noisy held-out bead (comparable to E5)\n", table("rel_err"), "",
           "## Against the noise-free truth\n", table("rel_err_truth")]
    (OUT / f"e5_sim_summary{tag}.md").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
