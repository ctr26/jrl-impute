"""Sweep imputers x bead counts x seeds on the simulated variable-PSF scene.

Run:  python sweep.py                       # 5 seeds, beads 25..400, all imputers
      python sweep.py --seeds 2 --beads 50 200 --imputers mean rbf

Writes <outdir>/sweep_raw.csv, sweep_summary.csv, sweep_tables.md and sweep.png.
Bead locations are drawn per (seed, beads) and shared by every imputer; bead
sets for different counts are independent draws, not nested.
Metrics per run:
  psf_rmse   RMSE of imputed vs true PSF patches on the non-bead voxels
  ssim       SSIM vs truth of RL with the imputed H
  ssim_true  SSIM vs truth of RL with the true H (oracle, one per seed)
  dssim      ssim - ssim_true, paired per seed (summary only)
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


def sweep(seeds, beads_list, imputers, scale=8.0, max_iter=30, psf_field="radial"):
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        astro, shape, patches, H, noisy = sd.simulate_scene(scale, None, True, rng, psf_field)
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
    """Per (imputer, beads): arithmetic and geometric RMSE stats, raw SSIM, and
    SSIM paired against the true-H oracle of the same seed (shared noise cancels)."""
    df = df.assign(dssim=df.ssim - df.ssim_true, log_rmse=np.log(df.psf_rmse))
    g = df.groupby(["imputer", "beads"])
    out = g[["psf_rmse", "ssim", "dssim", "t_impute"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["psf_rmse_gmean"] = np.exp(g["log_rmse"].mean())
    out["psf_rmse_gsd"] = np.exp(g["log_rmse"].std().fillna(0))
    out["dssim_npos"] = g["dssim"].apply(lambda x: int((x > 0).sum()))
    out["n"] = g.size()
    out["ssim_true_mean"] = g["ssim_true"].mean()
    return out.reset_index()


def ordered(imputers):
    """Canonical IMPUTERS order, so merged groups and colours never depend on CLI order."""
    return [m for m in sd.IMPUTERS if m in set(imputers)]


def merge_identical(summary, imputers, rtol=5e-3):
    """Group imputers whose plotted means agree within rtol (indistinguishable
    on the plot), so no line hides under another. The CSVs keep every imputer."""
    groups = []
    for method in ordered(imputers):
        d = summary[summary.imputer == method].sort_values("beads")
        key = d[["psf_rmse_gmean", "ssim_mean"]].to_numpy()
        for g in groups:
            if np.allclose(g["key"], key, rtol=rtol, atol=0):
                g["names"].append(method)
                break
        else:
            groups.append({"key": key, "names": [method]})
    return [g["names"] for g in groups]


def plot(summary, imputers, path):
    if len(sd.IMPUTERS) > len(COLORS):
        raise ValueError("more imputers than categorical slots: fold or facet instead")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for names in merge_identical(summary, imputers):
        method = names[0]
        i = list(sd.IMPUTERS).index(method)  # colour follows the imputer, not its rank
        d = summary[summary.imputer == method].sort_values("beads")
        style = dict(color=COLORS[i], lw=2, marker=MARKERS[i], ms=7, mec="white", mew=1,
                     solid_capstyle="round", label=" ≈ ".join(names))
        # Left: geometric mean, band x/÷ geometric sd (log axis)
        gm, gs = d.psf_rmse_gmean.to_numpy(), d.psf_rmse_gsd.to_numpy()
        axes[0].fill_between(d.beads, gm / gs, gm * gs, color=COLORS[i], alpha=0.12, lw=0)
        axes[0].plot(d.beads, gm, **style)
        # Right: SSIM minus the same seed's true-H SSIM, mean ± sd
        m, sdev = d.dssim_mean.to_numpy(), d.dssim_std.fillna(0).to_numpy()
        axes[1].fill_between(d.beads, m - sdev, m + sdev, color=COLORS[i], alpha=0.12, lw=0)
        axes[1].plot(d.beads, m, **style)
    axes[1].axhline(0, color=INK_2, lw=1, zorder=0)
    axes[1].annotate("true H", (summary.beads.min(), 0), xytext=(0, 4),
                     textcoords="offset points", ha="left", va="bottom", color=INK_2,
                     fontsize=9)
    titles = ["PSF RMSE on imputed voxels (log; geometric mean ×/÷ sd)",
              "SSIM − SSIM with true H, paired per seed (mean ± sd)"]
    for ax, title in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xticks(sorted(summary.beads.unique()))
        ax.set_xticklabels(sorted(summary.beads.unique()))
        ax.minorticks_off()
        ax.set_xlabel("beads (measured PSFs, log)", color=INK_2)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
        ax.grid(True, color=GRID, lw=1, ls="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, length=0)
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=9, ncol=2, labelcolor=INK)
    n = int(summary.n.max())
    field = summary.psf_field.iloc[0] if "psf_field" in summary else "radial"
    fig.suptitle(f"Imputer sweep, 64x64 {field} variable-PSF scene, {n} seeds",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def markdown_tables(summary):
    """Tables for docs/method.md, generated so the docs cannot drift from the CSV."""
    beads = sorted(summary.beads.unique())
    head = "| imputer | " + " | ".join(str(b) for b in beads) + " |\n|---|" + "---|" * len(beads)

    def table(cell):
        rows = [head]
        for m in ordered(summary.imputer):
            d = summary[summary.imputer == m].set_index("beads")
            rows.append(f"| {m} | " + " | ".join(cell(d.loc[b]) for b in beads) + " |")
        return "\n".join(rows)

    rmse = table(lambda r: f"{r.psf_rmse_mean:.5f} ± {r.psf_rmse_std:.5f}")
    dssim = table(lambda r: f"{r.dssim_mean:+.4f} ± {r.dssim_std:.4f} ({int(r.dssim_npos)}/{int(r.n)})")
    ssim = table(lambda r: f"{r.ssim_mean:.4f} ± {r.ssim_std:.4f}")
    t = table(lambda r: f"{r.t_impute_mean:.3f}")
    oracle = summary.groupby("beads").ssim_true_mean.first().mean()
    return (f"**PSF RMSE on imputed voxels** (mean ± sd over seeds, lower is better):\n\n{rmse}\n\n"
            f"**ΔSSIM vs true `H`, paired per seed** (mean ± sd; in brackets, the runs "
            f"where the imputed `H` beat the oracle):\n\n{dssim}\n\n"
            f"**Raw SSIM of RL with imputed `H̃`** (mean ± sd; RL with the true `H` scores "
            f"{oracle:.4f}; the sd is mostly the noise realisation shared by all imputers):\n\n{ssim}\n\n"
            f"**Mean time per imputation, s** (64×64):\n\n{t}\n")


def replot(summary_csv, path, imputers=None):
    summary = pd.read_csv(summary_csv)
    plot(summary, imputers or ordered(summary.imputer), path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--beads", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    p.add_argument("--imputers", nargs="+", default=list(sd.IMPUTERS),
                   choices=list(sd.IMPUTERS))
    p.add_argument("--max-iter", type=int, default=30)
    p.add_argument("--outdir", default="output")
    p.add_argument("--psf-field", choices=sd.PSF_FIELDS, default="radial",
                   help="variable-PSF model (see simulate_demo.make_psf_at)")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    df = sweep(a.seeds, a.beads, a.imputers, max_iter=a.max_iter, psf_field=a.psf_field)
    summary = summarise(df).assign(psf_field=a.psf_field)
    df.to_csv(os.path.join(a.outdir, "sweep_raw.csv"), index=False)
    summary.to_csv(os.path.join(a.outdir, "sweep_summary.csv"), index=False, float_format="%.6g")
    with open(os.path.join(a.outdir, "sweep_tables.md"), "w") as f:
        f.write(markdown_tables(summary))
    plot(summary, a.imputers, os.path.join(a.outdir, "sweep.png"))
    return summary


if __name__ == "__main__":
    main()
