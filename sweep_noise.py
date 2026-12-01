"""Sweep imputers x bead photon counts x seeds: how bead measurement noise hurts.

Run:  python sweep_noise.py --outdir docs/figures      # 100 beads, 5 seeds, ~6-12 min
      python sweep_noise.py --outdir docs/figures --background 10 --read-noise 2 \
          --prefix noise_camera                          # camera noise on the beads
      python sweep_noise.py --seeds 2 --photons 1e3 exact --imputers mean gp

Each bead PSF is measured with Poisson noise at a fixed photon budget per bead
(simulate_demo.measure_beads); "exact" is the noiseless case of sweep.py.
--background / --read-noise add camera noise per bead-patch pixel (background
photons, subtracted as a known offset, and Gaussian read noise in electrons).
Every run is repeated with denoise off (bead rows kept as measured) and on
(position-aware imputers also replace bead rows with their fit; mean / knn /
iterative are unaffected by the switch).

Bead locations are drawn per (seed, beads) and shared by every photon level,
imputer and denoise setting, so all comparisons within a seed are paired.

Writes <outdir>/<prefix>_raw.csv, _summary.csv, _tables.md and <prefix>.png
(prefix "noise" by default).
Metrics per run:
  psf_rmse_all  RMSE of the final PSF table vs truth over all voxels (bead
                rows now carry error too, so this is the headline PSF metric)
  psf_rmse      the same on the non-bead voxels only (comparable with sweep.py)
  ssim          SSIM vs truth of RL with the imputed H
  ssim_true     SSIM vs truth of RL with the true H (oracle, one per seed)
  dssim         ssim - ssim_true, paired per seed (summary only)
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
from sweep import COLORS, GRID, INK, INK_2, MARKERS, ordered

EXACT = np.inf  # photon level standing for noiseless beads


def parse_photons(values):
    return [EXACT if str(v).lower() in ("exact", "inf") else float(v) for v in values]


def sweep(seeds, photons_list, imputers, beads=100, scale=8.0, max_iter=30,
          background=0.0, read_noise=0.0):
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        astro, shape, patches, H, noisy = sd.simulate_scene(scale, None, True, rng)
        ssim_true = sd.score(astro, sd.deconvolve(H, noisy, shape, max_iter))
        for photons in photons_list:
            for denoise in (False, True):
                for method in imputers:
                    # Same bead locations for every photon level / imputer / setting,
                    # and the same noise draw for every imputer at a given level.
                    bead_rng = np.random.default_rng([seed, beads])
                    tic = time.time()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        _, P_fixed, nuked = sd.nuke_and_impute(
                            patches, shape, beads, method, bead_rng,
                            None if photons == EXACT else photons, denoise,
                            background, read_noise)
                    t_impute = time.time() - tic
                    H_fixed = sd.build_measurement_matrix(shape, P_fixed)
                    rows.append(dict(
                        seed=seed, beads=beads, photons=photons, denoise=denoise,
                        background=background, read_noise=read_noise,
                        imputer=method,
                        psf_rmse_all=float(np.sqrt(np.mean((P_fixed - patches) ** 2))),
                        psf_rmse=float(np.sqrt(np.mean((P_fixed[nuked] - patches[nuked]) ** 2))),
                        ssim=sd.score(astro, sd.deconvolve(H_fixed, noisy, shape, max_iter)),
                        ssim_true=ssim_true, t_impute=t_impute))
                    r = rows[-1]
                    print(f"seed={seed} photons={photons:<8g} denoise={int(denoise)} "
                          f"{method:>9}  rmse_all={r['psf_rmse_all']:.5f}  "
                          f"dssim={r['ssim'] - ssim_true:+.4f}")
    return pd.DataFrame(rows)


def summarise(df):
    df = df.assign(dssim=df.ssim - df.ssim_true, log_rmse=np.log(df.psf_rmse_all))
    g = df.groupby(["denoise", "imputer", "photons"])
    out = g[["psf_rmse_all", "psf_rmse", "ssim", "dssim", "t_impute"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["psf_rmse_all_gmean"] = np.exp(g["log_rmse"].mean())
    out["psf_rmse_all_gsd"] = np.exp(g["log_rmse"].std().fillna(0))
    out["dssim_npos"] = g["dssim"].apply(lambda x: int((x > 0).sum()))
    out["n"] = g.size()
    return out.reset_index()


def _xpos(photons, levels):
    """Plot position: finite levels as they are, 'exact' one decade past the largest."""
    finite = [p for p in levels if np.isfinite(p)]
    top = max(finite) * 10 if finite else 1.0
    return np.where(np.isfinite(photons), photons, top)


def merge_identical(sub, imputers, rtol=3e-2):
    """Group imputers whose plotted means agree within rtol (visually identical)."""
    groups = []
    for method in ordered(imputers):
        d = sub[sub.imputer == method].sort_values("photons")
        key = d[["psf_rmse_all_gmean", "dssim_mean"]].to_numpy()
        for grp in groups:
            if np.allclose(grp["key"], key, rtol=rtol, atol=1e-5):
                grp["names"].append(method)
                break
        else:
            groups.append({"key": key, "names": [method]})
    return [grp["names"] for grp in groups]


def plot(summary, imputers, path):
    levels = sorted(summary.photons.unique())
    xticks = _xpos(np.array(levels), levels)
    xlabels = ["exact" if not np.isfinite(p) else f"{p:.0e}".replace("e+0", "e") for p in levels]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey="col")
    for row, denoise in enumerate((False, True)):
        sub = summary[summary.denoise == denoise]
        for names in merge_identical(sub, imputers):
            method = names[0]
            i = list(sd.IMPUTERS).index(method)
            d = sub[sub.imputer == method].sort_values("photons")
            x = _xpos(d.photons.to_numpy(), levels)
            style = dict(color=COLORS[i], lw=2, marker=MARKERS[i], ms=7, mec="white", mew=1,
                         solid_capstyle="round", label=" ≈ ".join(names))
            gm, gs = d.psf_rmse_all_gmean.to_numpy(), d.psf_rmse_all_gsd.to_numpy()
            axes[row, 0].fill_between(x, gm / gs, gm * gs, color=COLORS[i], alpha=0.12, lw=0)
            axes[row, 0].plot(x, gm, **style)
            m, sdev = d.dssim_mean.to_numpy(), d.dssim_std.fillna(0).to_numpy()
            axes[row, 1].fill_between(x, m - sdev, m + sdev, color=COLORS[i], alpha=0.12, lw=0)
            axes[row, 1].plot(x, m, **style)
        axes[row, 1].axhline(0, color=INK_2, lw=1, zorder=0)
        mode = "bead rows as measured" if not denoise else "bead rows refitted"
        axes[row, 0].set_title(f"{mode}: PSF RMSE, all voxels (log)",
                               loc="left", color=INK, fontsize=10)
        axes[row, 1].set_title(f"{mode}: SSIM − SSIM with true H, paired",
                               loc="left", color=INK, fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8.5, ncol=2, labelcolor=INK)
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.minorticks_off()
        ax.grid(True, color=GRID, lw=1, ls="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, length=0)
    for ax in axes[1]:
        ax.set_xlabel("photons per bead PSF (log)", color=INK_2)
    axes[0, 0].set_yscale("log")
    n, beads = int(summary.n.max()), int(summary.beads.iloc[0]) if "beads" in summary else None
    bg = float(summary.background.iloc[0]) if "background" in summary else 0.0
    rn = float(summary.read_noise.iloc[0]) if "read_noise" in summary else 0.0
    camera = (f", background {bg:g} photons/px, read noise {rn:g} e⁻" if bg or rn
              else ", photon noise only")
    fig.suptitle(f"Noisy beads, 64x64 variable-PSF scene, {beads} beads, {n} seeds{camera}",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def markdown_tables(summary):
    levels = sorted(summary.photons.unique())
    names = ["exact" if not np.isfinite(p) else f"{p:g}" for p in levels]
    head = ("| imputer | " + " | ".join(names) + " |\n|---|" + "---|" * len(levels))

    def table(denoise, cell):
        rows = [head]
        sub = summary[summary.denoise == denoise]
        for m in ordered(sub.imputer):
            d = sub[sub.imputer == m].set_index("photons")
            rows.append(f"| {m} | " + " | ".join(cell(d.loc[p]) for p in levels) + " |")
        return "\n".join(rows)

    def rmse(r):
        return f"{r.psf_rmse_all_mean:.5f} ± {r.psf_rmse_all_std:.5f}"

    def dssim(r):
        return f"{r.dssim_mean:+.4f} ± {r.dssim_std:.4f} ({int(r.dssim_npos)}/{int(r.n)})"

    out = []
    for denoise, label in ((False, "bead rows kept as measured"),
                           (True, "position-aware imputers also refit bead rows")):
        out.append(f"### {label.capitalize()}\n\n"
                   f"**PSF RMSE, all voxels** (mean ± sd over seeds, lower is better), "
                   f"by photons per bead:\n\n{table(denoise, rmse)}\n\n"
                   f"**ΔSSIM vs true `H`, paired per seed** (mean ± sd; runs beating the "
                   f"oracle in brackets):\n\n{table(denoise, dssim)}\n")
    return "\n".join(out)


def replot(summary_csv, path):
    summary = pd.read_csv(summary_csv)
    plot(summary, ordered(summary.imputer), path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--beads", type=int, default=100)
    p.add_argument("--photons", nargs="+", default=["1e2", "1e3", "1e4", "1e5", "exact"],
                   help="photons per bead PSF; 'exact' for noiseless beads")
    p.add_argument("--imputers", nargs="+", default=list(sd.IMPUTERS),
                   choices=list(sd.IMPUTERS))
    p.add_argument("--max-iter", type=int, default=30)
    p.add_argument("--background", type=float, default=0.0,
                   help="background photons per bead-patch pixel")
    p.add_argument("--read-noise", type=float, default=0.0,
                   help="read noise sd in electrons per bead-patch pixel")
    p.add_argument("--prefix", default="noise", help="output file prefix")
    p.add_argument("--outdir", default="output")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    df = sweep(a.seeds, parse_photons(a.photons), a.imputers, a.beads, max_iter=a.max_iter,
               background=a.background, read_noise=a.read_noise)
    summary = summarise(df).assign(beads=a.beads, background=a.background,
                                   read_noise=a.read_noise)
    out = lambda suffix: os.path.join(a.outdir, a.prefix + suffix)  # noqa: E731
    df.to_csv(out("_raw.csv"), index=False)
    summary.to_csv(out("_summary.csv"), index=False, float_format="%.6g")
    with open(out("_tables.md"), "w") as f:
        f.write(markdown_tables(summary))
    plot(summary, a.imputers, out(".png"))
    return summary


if __name__ == "__main__":
    main()
