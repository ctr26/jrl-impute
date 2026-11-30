"""Sweep imputers x bead counts x seeds on the simulated variable-PSF scene.

Run:  python sweep.py                       # 5 seeds, beads 25..400, all imputers
      python sweep.py --seeds 2 --beads 50 200 --imputers mean rbf

Writes <outdir>/sweep_raw.csv, <outdir>/sweep_summary.csv and <outdir>/sweep.png.
Metrics per run:
  psf_rmse   RMSE of imputed vs true PSF patches on the non-bead voxels
  ssim       SSIM vs truth of RL with the imputed H
  ssim_true  SSIM vs truth of RL with the true H (oracle, one per seed)
"""

import argparse
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulate_demo as sd

# Categorical slots 1-7, fixed order (validated: dataviz validate_palette.js, light mode)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def sweep(seeds, beads_list, imputers, scale=8.0, max_iter=30):
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        astro, shape, patches, H, noisy = sd.simulate_scene(scale, None, True, rng)
        ssim_true = sd.score(astro, sd.deconvolve(H, noisy, shape, max_iter))
        for beads in beads_list:
            for method in imputers:
                # Same bead locations for every imputer at a given (seed, beads)
                bead_rng = np.random.default_rng([seed, beads])
                tic = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # GP / iterative convergence chatter
                    _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, beads, method,
                                                           bead_rng)
                t_impute = time.time() - tic
                H_fixed = sd.build_measurement_matrix(shape, P_fixed)
                rows.append(dict(
                    seed=seed, beads=beads, imputer=method,
                    psf_rmse=float(np.sqrt(np.mean((P_fixed[nuked] - patches[nuked]) ** 2))),
                    ssim=sd.score(astro, sd.deconvolve(H_fixed, noisy, shape, max_iter)),
                    ssim_true=ssim_true, t_impute=t_impute))
                print(f"seed={seed} beads={beads:<4} {method:>9}  "
                      f"rmse={rows[-1]['psf_rmse']:.5f}  ssim={rows[-1]['ssim']:.4f}")
    return pd.DataFrame(rows)


def summarise(df):
    g = df.groupby(["imputer", "beads"])
    out = g[["psf_rmse", "ssim", "t_impute"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["ssim_true_mean"] = g["ssim_true"].mean()
    return out.reset_index()


def merge_identical(summary, imputers, rtol=5e-3):
    """Group imputers whose means agree within rtol (indistinguishable on the
    plot), so no line hides under another. The CSVs keep every imputer."""
    groups = []
    for method in imputers:
        d = summary[summary.imputer == method].sort_values("beads")
        key = d[["psf_rmse_mean", "ssim_mean"]].to_numpy()
        for g in groups:
            if np.allclose(g["key"], key, rtol=rtol, atol=0):
                g["names"].append(method)
                break
        else:
            groups.append({"key": key, "names": [method]})
    return [g["names"] for g in groups]


def plot(summary, imputers, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    panels = [("psf_rmse", "PSF RMSE on imputed voxels (log)", True),
              ("ssim", "SSIM of RL with imputed H", False)]
    for ax, (metric, title, logy) in zip(axes, panels):
        for names in merge_identical(summary, imputers):
            method = names[0]
            i = list(sd.IMPUTERS).index(method)  # colour follows the imputer, not its rank
            d = summary[summary.imputer == method].sort_values("beads")
            m, s = d[f"{metric}_mean"].to_numpy(), d[f"{metric}_std"].fillna(0).to_numpy()
            ax.fill_between(d.beads, m - s if not logy else np.maximum(m - s, m * 0.05), m + s,
                            color=COLORS[i], alpha=0.12, linewidth=0)
            ax.plot(d.beads, m, color=COLORS[i], lw=2, marker=MARKERS[i], ms=6,
                    mec="white", mew=1.5, solid_capstyle="round", label=" ≈ ".join(names))
        if metric == "ssim":
            oracle = summary.groupby("beads")["ssim_true_mean"].first()
            ax.axhline(oracle.mean(), color=INK_2, lw=1, zorder=0)
            ax.annotate("true H", (oracle.index.max(), oracle.mean()), xytext=(0, 4),
                        textcoords="offset points", ha="right", va="bottom",
                        color=INK_2, fontsize=9)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(sorted(summary.beads.unique()))
        ax.set_xticklabels(sorted(summary.beads.unique()))
        ax.minorticks_off()
        ax.set_xlabel("beads (measured PSFs, log)", color=INK_2)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.grid(True, color=GRID, lw=1, ls="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, length=0)
    axes[0].legend(frameon=False, fontsize=9, ncol=2, labelcolor=INK)
    fig.suptitle("Imputer sweep, 64x64 variable-PSF scene, mean ± sd over seeds",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def replot(summary_csv, path, imputers=None):
    summary = pd.read_csv(summary_csv)
    plot(summary, imputers or [m for m in sd.IMPUTERS if m in set(summary.imputer)], path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--beads", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    p.add_argument("--imputers", nargs="+", default=list(sd.IMPUTERS),
                   choices=list(sd.IMPUTERS))
    p.add_argument("--max-iter", type=int, default=30)
    p.add_argument("--outdir", default="output")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    df = sweep(a.seeds, a.beads, a.imputers, max_iter=a.max_iter)
    summary = summarise(df)
    df.to_csv(os.path.join(a.outdir, "sweep_raw.csv"), index=False)
    summary.to_csv(os.path.join(a.outdir, "sweep_summary.csv"), index=False, float_format="%.6g")
    plot(summary, a.imputers, os.path.join(a.outdir, "sweep.png"))
    return summary


if __name__ == "__main__":
    main()
