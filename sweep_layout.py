"""Two sweeps on the simulated variable-PSF scene: bead placement and image size.

Run:  python sweep_layout.py layout --outdir docs/figures   # 5 layouts x 3 bead counts
      python sweep_layout.py size   --outdir docs/figures   # 64, 128, 256 px
      python sweep_layout.py layout --seeds 2 --imputers mean rbf   # quick check

layout  Every imputer at 64x64 with beads placed by each simulate_demo.BEAD_LAYOUTS
        entry (random, grid, clustered, centre, edge). Bead positions are shared by
        every imputer, so comparisons within a seed are paired, and nested across
        bead counts for every layout except grid (see bead_sets).
size    Every imputer at 64, 128 and 256 px (scale 8, 4, 2) with random beads.
        The PSF field is defined in field coordinates, so a larger image samples
        the same smooth field more finely, with the PSF still 7x7 pixels.
        `knn` is skipped at 256 px by default: one fit took over 10 minutes in a
        single trial (not logged).

Beads are exact (noiseless), as in sweep.py. Writes <outdir>/<mode>_raw.csv,
<mode>_summary.csv, <mode>_tables.md and <mode>.png.
Metrics per run (as in sweep.py):
  psf_rmse   RMSE of imputed vs true PSF patches on the non-bead voxels
  ssim       SSIM vs truth of RL with the imputed H
  ssim_true  SSIM vs truth of RL with the true H (oracle, one per seed and size)
  dssim      ssim - ssim_true, paired per seed (summary only)
  t_impute   wall time of the imputation, seconds
  t_rl       wall time of RL with the imputed H, seconds
Run the two modes one after the other: timings are wall times and assume an idle machine.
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

SIZE_SCALE = {64: 8.0, 128: 4.0, 256: 2.0}


def _one(astro, shape, patches, noisy, beads_idx, method, max_iter):
    tic = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # GP / iterative convergence chatter
        _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, len(beads_idx), method,
                                               None, beads_idx=beads_idx)
    t_impute = time.time() - tic
    H_fixed = sd.build_measurement_matrix(shape, P_fixed)
    tic = time.time()
    x = sd.deconvolve(H_fixed, noisy, shape, max_iter)
    t_rl = time.time() - tic
    return dict(psf_rmse=float(np.sqrt(np.mean((P_fixed[nuked] - patches[nuked]) ** 2))),
                ssim=sd.score(astro, x), t_impute=t_impute, t_rl=t_rl)


def bead_sets(shape, beads_list, layout, seed):
    """Bead indices per count for one (seed, layout). Seeded by the layout's index in
    BEAD_LAYOUTS, so a subset run reproduces the full run. Every layout except grid
    is nested: one draw at the largest count, sliced, so only the count changes
    (clusters keep their centres). A grid is rebuilt for each count."""
    li = sd.BEAD_LAYOUTS.index(layout)
    if layout == "grid":
        return {b: sd.place_beads(shape, b, layout, np.random.default_rng([seed, li, b]))
                for b in beads_list}
    full = sd.place_beads(shape, max(beads_list), layout, np.random.default_rng([seed, li]))
    return {b: full[:b] for b in beads_list}


def sweep_layout(seeds, beads_list, layouts, imputers, max_iter=30):
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        astro, shape, patches, H, noisy = sd.simulate_scene(8.0, None, True, rng)
        ssim_true = sd.score(astro, sd.deconvolve(H, noisy, shape, max_iter))
        for layout in layouts:
            sets = bead_sets(shape, beads_list, layout, seed)
            for beads in beads_list:
                for method in imputers:
                    # Same bead positions for every imputer at (seed, layout, beads)
                    r = _one(astro, shape, patches, noisy, sets[beads], method, max_iter)
                    rows.append(dict(seed=seed, layout=layout, beads=beads, imputer=method,
                                     ssim_true=ssim_true, **r))
                    print(f"seed={seed} {layout:>9} beads={beads:<4} {method:>9}  "
                          f"rmse={r['psf_rmse']:.5f}  ssim={r['ssim']:.4f}", flush=True)
    return pd.DataFrame(rows)


def sweep_size(seeds, beads_list, sizes, imputers, skip, max_iter=30):
    rows = []
    for size in sizes:
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            astro, shape, patches, H, noisy = sd.simulate_scene(SIZE_SCALE[size], None,
                                                                True, rng)
            ssim_true = sd.score(astro, sd.deconvolve(H, noisy, shape, max_iter))
            sets = bead_sets(shape, beads_list, "random", seed)
            for beads in beads_list:
                for method in imputers:
                    if (method, size) in skip:
                        continue
                    r = _one(astro, shape, patches, noisy, sets[beads], method, max_iter)
                    rows.append(dict(seed=seed, size=size, beads=beads, imputer=method,
                                     ssim_true=ssim_true, **r))
                    print(f"size={size} seed={seed} beads={beads:<4} {method:>9}  "
                          f"rmse={r['psf_rmse']:.5f}  ssim={r['ssim']:.4f}  "
                          f"t={r['t_impute']:.1f}s", flush=True)
    return pd.DataFrame(rows)


def summarise(df, keys):
    df = df.assign(dssim=df.ssim - df.ssim_true, log_rmse=np.log(df.psf_rmse))
    g = df.groupby(keys)
    out = g[["psf_rmse", "ssim", "dssim", "t_impute", "t_rl"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["psf_rmse_gmean"] = np.exp(g["log_rmse"].mean())
    out["psf_rmse_gsd"] = np.exp(g["log_rmse"].std().fillna(0))
    out["dssim_npos"] = g["dssim"].apply(lambda x: int((x > 0).sum()))
    out["n"] = g.size()
    return out.reset_index()


def _style_axes(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.grid(True, color=GRID, lw=1, ls="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)


def plot_layout(summary, imputers, beads, path):
    """Grouped dot plot at one bead count: x = layout, one marker per imputer."""
    d = summary[summary.beads == beads]
    layouts = [l for l in sd.BEAD_LAYOUTS if l in set(d.layout)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.8 / len(imputers)
    for j, method in enumerate(imputers):
        i = list(sd.IMPUTERS).index(method)
        dm = d[d.imputer == method].set_index("layout").reindex(layouts)
        x = np.arange(len(layouts)) - 0.4 + width * (j + 0.5)
        style = dict(color=COLORS[i], marker=MARKERS[i], ms=7, mec="white", mew=1,
                     ls="none", label=method)
        gm, gs = dm.psf_rmse_gmean.to_numpy(), dm.psf_rmse_gsd.to_numpy()
        axes[0].errorbar(x, gm, yerr=[gm - gm / gs, gm * gs - gm], ecolor=COLORS[i],
                         elinewidth=1.5, capsize=0, **style)
        m, s = dm.dssim_mean.to_numpy(), dm.dssim_std.fillna(0).to_numpy()
        axes[1].errorbar(x, m, yerr=s, ecolor=COLORS[i], elinewidth=1.5, capsize=0,
                         **style)
    axes[1].axhline(0, color=INK_2, lw=1, zorder=0)
    for ax in axes:
        ax.set_xticks(range(len(layouts)))
        ax.set_xticklabels(layouts)
    axes[0].set_yscale("log")
    _style_axes(axes[0], "PSF RMSE on imputed voxels (log; geometric mean ×/÷ sd)")
    _style_axes(axes[1], "SSIM − SSIM with true H, paired per seed (mean ± sd)")
    axes[0].legend(frameon=False, fontsize=9, ncol=2, labelcolor=INK)
    fig.suptitle(f"Bead placement, 64x64 variable-PSF scene, {beads} beads, "
                 f"{int(d.n.max())} seeds", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_size(summary, imputers, beads, path):
    d = summary[summary.beads == beads]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    # Imputers whose lines coincide (RMSE within 5 %, ΔSSIM within 1e-4) share one line
    groups = []
    for method in imputers:
        dm = d[d.imputer == method].sort_values("size")
        key = (dm.psf_rmse_gmean.to_numpy(), dm.dssim_mean.to_numpy())
        for g in groups:
            if (g["key"][0].shape == key[0].shape
                    and np.allclose(g["key"][0], key[0], rtol=5e-2, atol=0)
                    and np.allclose(g["key"][1], key[1], rtol=0, atol=1e-4)):
                g["names"].append(method)
                break
        else:
            groups.append({"key": key, "names": [method]})
    for g in groups:
        method = g["names"][0]
        i = list(sd.IMPUTERS).index(method)
        dm = d[d.imputer == method].sort_values("size")
        if dm.empty:
            continue
        style = dict(color=COLORS[i], lw=2, marker=MARKERS[i], ms=7, mec="white", mew=1,
                     label=" ≈ ".join(g["names"]))
        axes[0].plot(dm["size"], dm.psf_rmse_gmean, **style)
        axes[1].plot(dm["size"], dm.dssim_mean, **style)
    for method in imputers:  # timings differ even where accuracy coincides: plot all
        i = list(sd.IMPUTERS).index(method)
        dm = d[d.imputer == method].sort_values("size")
        axes[2].plot(dm["size"], dm.t_impute_mean, color=COLORS[i], lw=2, marker=MARKERS[i],
                     ms=7, mec="white", mew=1, label=method)
    axes[1].axhline(0, color=INK_2, lw=1, zorder=0)
    titles = ["PSF RMSE on imputed voxels (log)", "SSIM − SSIM with true H (paired)",
              "Imputation time, s (log)"]
    for ax, t in zip(axes, titles):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(d["size"].unique()))
        ax.set_xticklabels(sorted(d["size"].unique()))
        ax.minorticks_off()
        ax.set_xlabel("image side, px (log)", color=INK_2)
        _style_axes(ax, t)
    axes[0].set_yscale("log")
    axes[2].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=9, ncol=1, labelcolor=INK)
    axes[2].legend(frameon=False, fontsize=8, ncol=2, labelcolor=INK)
    fig.suptitle(f"Image size, variable-PSF scene, {beads} random beads, "
                 f"{int(d.n.max())} seeds", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def markdown_table(summary, col_key, value, fmt, beads):
    d = summary[summary.beads == beads]
    cols = [c for c in (sd.BEAD_LAYOUTS if col_key == "layout" else sorted(d[col_key].unique()))
            if c in set(d[col_key])]
    head = (f"| imputer | " + " | ".join(str(c) for c in cols) + " |\n|---|"
            + "---|" * len(cols))
    lines = [head]
    for method in ordered(d.imputer.unique()):
        cells = []
        for c in cols:
            r = d[(d.imputer == method) & (d[col_key] == c)]
            cells.append(fmt(r.iloc[0]) if len(r) else "–")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["layout", "size"])
    p.add_argument("--seeds", type=int, default=None, help="default 5 (layout), 3 (size)")
    p.add_argument("--beads", type=int, nargs="+", default=None,
                   help="default 50 100 200 (layout), 100 400 (size)")
    p.add_argument("--layouts", nargs="+", default=list(sd.BEAD_LAYOUTS),
                   choices=sd.BEAD_LAYOUTS)
    p.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256],
                   choices=sorted(SIZE_SCALE))
    p.add_argument("--imputers", nargs="+", default=list(sd.IMPUTERS), choices=list(sd.IMPUTERS))
    p.add_argument("--with-knn-256", action="store_true", help="also run knn at 256 px")
    p.add_argument("--outdir", default="output")
    a = p.parse_args(argv)
    imputers = ordered(a.imputers)
    os.makedirs(a.outdir, exist_ok=True)
    rmse = lambda r: f"{r.psf_rmse_gmean:.5f}"
    dssim = lambda r: f"{r.dssim_mean:+.4f} ({int(r.dssim_npos)}/{int(r.n)})"

    if a.mode == "layout":
        seeds, beads_list = a.seeds or 5, a.beads or [50, 100, 200]
        df = sweep_layout(seeds, beads_list, a.layouts, imputers)
        keys, col = ["imputer", "layout", "beads"], "layout"
    else:
        seeds, beads_list = a.seeds or 3, a.beads or [100, 400]
        skip = set() if a.with_knn_256 else {("knn", 256)}
        df = sweep_size(seeds, beads_list, a.sizes, imputers, skip)
        keys, col = ["imputer", "size", "beads"], "size"
    summary = summarise(df, keys)
    df.to_csv(os.path.join(a.outdir, f"{a.mode}_raw.csv"), index=False)
    summary.to_csv(os.path.join(a.outdir, f"{a.mode}_summary.csv"), index=False)

    md = []
    for b in beads_list:
        md += [f"### {b} beads\n", "**PSF RMSE on imputed voxels** (geometric mean over "
               "seeds, lower is better):\n", markdown_table(summary, col, None, rmse, b), "",
               "**ΔSSIM vs true H**, paired per seed (mean; runs above the true H in "
               "brackets):\n", markdown_table(summary, col, None, dssim, b), ""]
        if a.mode == "size":
            md += ["**Imputation time**, s (mean):\n",
                   markdown_table(summary, col, None, lambda r: f"{r.t_impute_mean:.2f}", b),
                   "", "**RL time** with the imputed H, 30 iterations, s (mean):\n",
                   markdown_table(summary, col, None, lambda r: f"{r.t_rl_mean:.2f}", b), ""]
    with open(os.path.join(a.outdir, f"{a.mode}_tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    plot_b = 100 if 100 in beads_list else beads_list[0]
    (plot_layout if a.mode == "layout" else plot_size)(
        summary, imputers, plot_b, os.path.join(a.outdir, f"{a.mode}.png"))
    print(f"wrote {a.outdir}/{a.mode}_*")
    return summary


if __name__ == "__main__":
    main()
