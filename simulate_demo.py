"""Simulate RL deconvolution with a PSF measured at a few beads and imputed elsewhere."""
# Can use Richardson Lucy to deconvolve with a spatially varying PSF
# 1) Use spatially invariant PSF for RL on skimage image
# 2) Use spatially varying PSF for RL on skimage
#   How do abberate  - skip
# 3) Put NaNs in matrix and impute
#
# Run:  python simulate_demo.py                  # boxcar PSF, 64x64 test card
#       python simulate_demo.py --variable-psf   # Gaussian PSF widening with radius
#       python simulate_demo.py --help
#
# The PSF table is imputed in patch space (one row per voxel, one column per
# PSF pixel), not in the full measurement matrix. Pixel-space rows of H are
# shifted copies of the PSF, so a column-wise imputer cannot recover a fully
# missing row from them. See docs/method.md.

# https://scikit-learn.org/stable/modules/impute.html
# https://en.wikipedia.org/wiki/Matrix_completion
# https://en.wikipedia.org/wiki/Netflix_Prize
# https://stackoverflow.com/questions/17982931/matrix-completion-in-python

# https://scikit-image.org/docs/dev/api/skimage.restoration.html#skimage.restoration.richardson_lucy

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse
from scipy.signal import convolve2d as conv2
from skimage import color, data
from skimage.metrics import structural_similarity as ssim
from skimage.transform import rescale

from scipy.interpolate import RBFInterpolator
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

import richardson_lucy

# %% Coordinate -> PSF regressors
# A nuked row has only its coordinates observed, so imputing it is regression
# from (row, col) to the PSF patch, fitted on the bead rows.


class CoordRegressor:
    """Imputer adaptor: X = [coords | patches with NaN rows] -> X with rows filled.

    With replace_observed=True the bead rows are also replaced by the model's
    prediction at the bead, so a smoothing model (GP with a noise term, PCA
    projection) can denoise noisy bead measurements. An exact interpolator
    (rbf with smoothing=0) returns the bead rows unchanged either way.
    """

    def __init__(self, model, replace_observed=False):
        self.model, self.replace_observed = model, replace_observed

    def fit_transform(self, X):
        coords, P = X[:, :2], X[:, 2:].copy()
        missing = np.isnan(P).any(axis=1)
        self.model.fit(coords[~missing], P[~missing])
        fill = slice(None) if self.replace_observed else missing
        P[fill] = self.model.predict(coords[fill])
        return np.hstack([coords, P])


class RBFRegressor:
    """Thin-plate-spline interpolation of each PSF pixel over the field."""

    def __init__(self, kernel="thin_plate_spline", smoothing=0.0):
        self.kernel, self.smoothing = kernel, smoothing

    def fit(self, coords, P):
        # The TPS carries a degree-1 polynomial: it needs >= 3 non-collinear
        # points. Otherwise fall back to the mean patch.
        self.f, self.const = None, P.mean(axis=0)
        if len(coords) >= 3:
            try:
                self.f = RBFInterpolator(coords, P, kernel=self.kernel,
                                         smoothing=self.smoothing)
            except np.linalg.LinAlgError:
                pass
        return self

    def predict(self, coords):
        if self.f is None:
            return np.tile(self.const, (len(coords), 1))
        return self.f(coords)


class PCARegressor:
    """Low-rank PSF basis from the beads; interpolate the PC weights over the field."""

    def __init__(self, n_components=5, regressor=RBFRegressor):
        self.n_components, self.regressor = n_components, regressor

    def fit(self, coords, P):
        self.pca = PCA(n_components=min(self.n_components, len(P) - 1)).fit(P)
        self.reg = self.regressor().fit(coords, self.pca.transform(P))
        return self

    def predict(self, coords):
        return self.pca.inverse_transform(self.reg.predict(coords))


class GPRegressor:
    """GP over the field, one shared kernel for all PSF pixels.

    Targets are centred on the mean bead patch and divided by one global scale,
    not normalised per pixel. Per-pixel normalisation inflates the dim tail
    pixels, which are mostly noise when beads are noisy, and the shared kernel
    then explains everything as noise and predicts the mean.

    Length scale is in field widths and bounded below at 0.02 (about one voxel
    at 64x64): below that the optimiser finds a poor local optimum (l -> 0, the
    mean everywhere). A 1e-3 noise start plus restarts avoids the same trap
    for exact beads.
    """

    def __init__(self, length_scale_bounds=(0.02, 10.0)):
        self.length_scale_bounds = length_scale_bounds

    def fit(self, coords, P):
        self.mu = P.mean(axis=0)
        self.scale = (P - self.mu).std() or 1.0
        kernel = (ConstantKernel(1.0) * RBF(0.3, self.length_scale_bounds)
                  + WhiteKernel(1e-3, (1e-10, 1.0)))
        self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False,
                                           n_restarts_optimizer=2, random_state=0)
        self.gp.fit(coords, (P - self.mu) / self.scale)
        return self

    def predict(self, coords):
        return self.gp.predict(coords) * self.scale + self.mu


def gp_regressor():
    return GPRegressor()


IMPUTERS = {
    "mean": lambda: SimpleImputer(missing_values=np.nan, strategy="mean"),
    "knn": lambda: KNNImputer(missing_values=np.nan, n_neighbors=5, weights="distance"),
    "iterative": lambda: IterativeImputer(missing_values=np.nan, max_iter=10,
                                          min_value=0, random_state=0),
    "poly": lambda: CoordRegressor(make_pipeline(PolynomialFeatures(3), Ridge(alpha=1e-3))),
    "rbf": lambda: CoordRegressor(RBFRegressor()),
    "pca_rbf": lambda: CoordRegressor(PCARegressor()),
    "gp": lambda: CoordRegressor(gp_regressor()),
}

# %% PSF models


def psf_boxcar(size=3):
    return np.ones((size, size)) / size**2


def psf_guass(w=7, h=7, sigma=1.0):
    """Normalised Gaussian on a w x h pixel grid, sigma in pixels."""
    xx, yy = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    psf = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return psf / psf.sum()


def sigma_scale(r_dist, sigma_min=0.6, sigma_max=2.0):
    """PSF width growing with normalised radius r in [0, sqrt(2)]."""
    return sigma_min + (sigma_max - sigma_min) * r_dist / np.sqrt(2)


def psf_table(shape, psf_at):
    """One flattened PSF patch per voxel: array [N_v, k*k]."""
    return np.stack([psf_at(np.unravel_index(i, shape)).ravel()
                     for i in range(np.prod(shape))])


def make_psf_at(shape, variable, psf_size):
    if not variable:
        static_psf = psf_boxcar(psf_size)
        return lambda coords: static_psf
    yy, xx = np.meshgrid(np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]),
                         indexing="ij")
    r_map = np.sqrt(xx**2 + yy**2)
    return lambda coords: psf_guass(psf_size, psf_size, sigma_scale(r_map[coords]))


# %% Build measurement matrix.


def build_measurement_matrix(shape, patches):
    """H = [h_i,j]: row i is the image of a delta at voxel i blurred by patch i.

    Sparse CSR, [N_v x N_p]. The forward model is y = H.T @ x, which equals
    conv2(x, psf, 'same') when every patch is the same psf.
    """
    k = int(np.sqrt(patches.shape[1]))
    N = int(np.prod(shape))
    # conv2 'same' puts kernel tap m of a delta at q onto pixel q + m - (k-1)//2
    vr, vc = np.unravel_index(np.arange(N), shape)
    mr, mc = np.unravel_index(np.arange(k * k), (k, k))
    pr = vr[:, None] + mr[None, :] - (k - 1) // 2
    pc = vc[:, None] + mc[None, :] - (k - 1) // 2
    keep = (pr >= 0) & (pr < shape[0]) & (pc >= 0) & (pc < shape[1]) & (patches != 0)
    rows = np.broadcast_to(np.arange(N)[:, None], keep.shape)[keep]
    cols = np.ravel_multi_index((pr[keep], pc[keep]), shape)
    return scipy.sparse.csr_matrix((patches[keep], (rows, cols)), shape=(N, N))


def deconvolve(H, measured, shape, max_iter, verbose=False):
    x = richardson_lucy.matrix_reconstruction(H.T, measured, max_iter=max_iter,
                                              verbose=verbose)
    return x.reshape(shape)


# %% Matrix imputation


def measure_beads(patches, photons, rng):
    """Noisy bead PSF measurements: Poisson counts at `photons` per bead, renormalised.

    photons=None returns the exact patches (no RNG draws). A bead whose counts
    are all zero keeps a uniform patch, so every measured row is a valid PSF.
    """
    if photons is None:
        return patches.copy()
    counts = rng.poisson(photons * patches).astype(float)
    total = counts.sum(axis=1, keepdims=True)
    empty = total[:, 0] == 0
    counts[empty], total[empty] = 1.0, counts.shape[1]
    return counts / total


BEAD_LAYOUTS = ("random", "grid", "clustered", "centre", "edge")


def place_beads(shape, beads, layout, rng):
    """Voxel indices of `beads` distinct bead positions under a placement `layout`.

    random     uniform without replacement (the original behaviour, same RNG draw)
    grid       a near-square regular lattice over the field, jittered by at most
               a quarter cell so no two beads share a voxel. When `beads` is not
               n_r x n_c the surplus lattice points are left empty at random
               (vacancies), so coverage is a little uneven
    clustered  5 Gaussian clusters (sd 0.08 field widths) at random centres,
               as when beads aggregate on a slide
    centre     uniform inside the inner disk r <= 0.5 (field from -1 to 1), so the
               blurred corners must be extrapolated
    edge       uniform in the outer band r >= 0.8, so the sharp centre must be
               inferred from the rim

    For every layout except grid, the first k beads of a draw are themselves a
    valid k-bead draw of that layout, so callers can nest bead sets by slicing.
    Clustered points are clipped to the field, which piles a few onto the border.
    """
    N_v = int(np.prod(shape))
    if layout == "random":
        return rng.choice(N_v, size=beads, replace=False)
    yy, xx = np.meshgrid(np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]),
                         indexing="ij")
    r = np.sqrt(xx**2 + yy**2).ravel()
    if layout in ("centre", "edge"):
        pool = np.flatnonzero(r <= 0.5) if layout == "centre" else np.flatnonzero(r >= 0.8)
        if beads > pool.size:
            raise ValueError(f"{layout} layout holds at most {pool.size} beads")
        return rng.permutation(pool)[:beads]
    if layout == "grid":
        n_r = max(1, int(round(np.sqrt(beads * shape[0] / shape[1]))))
        n_c = int(np.ceil(beads / n_r))
        cy, cx = np.meshgrid((np.arange(n_r) + 0.5) / n_r, (np.arange(n_c) + 0.5) / n_c,
                             indexing="ij")
        pts = np.stack([cy.ravel(), cx.ravel()], axis=1)
        pts = pts[rng.permutation(len(pts))[:beads]]  # drop surplus lattice points at random
        pts += rng.uniform(-0.25, 0.25, pts.shape) / np.array([n_r, n_c])
        idx = _snap_unique(pts, shape, rng)
        return idx
    if layout == "clustered":
        centres = rng.uniform(0.1, 0.9, (5, 2))
        pts = centres[rng.integers(0, 5, beads)] + rng.normal(0, 0.08, (beads, 2))
        return _snap_unique(np.clip(pts, 0, 1 - 1e-9), shape, rng)
    raise ValueError(f"unknown bead layout {layout!r}; choose from {BEAD_LAYOUTS}")


def _snap_unique(pts, shape, rng):
    """Map points in [0, 1)^2 to voxel indices; move collisions to the nearest free
    voxel (Manhattan distance), breaking ties at random so moves have no direction."""
    rc = np.minimum((pts * np.array(shape)).astype(int), np.array(shape) - 1)
    taken, out = set(), []
    allrc = np.stack(np.unravel_index(np.arange(int(np.prod(shape))), shape), axis=1)
    for p in rc:
        i = int(np.ravel_multi_index(tuple(p), shape))
        if i in taken:
            d = np.abs(allrc - p).sum(axis=1).astype(float)
            d[list(taken)] = np.inf
            i = int(rng.choice(np.flatnonzero(d == d.min())))
        taken.add(i)
        out.append(i)
    return np.array(out)


def nuke_and_impute(patches, shape, beads, method, rng, bead_photons=None,
                    denoise_beads=False, bead_layout="random", beads_idx=None):
    """Keep `beads` random rows of the PSF table, NaN the rest, impute them.

    Voxel (row, col) coordinates are appended as always-observed features so
    position-aware imputers (everything except mean) can use them.

    bead_photons: if set, the kept rows are Poisson-noisy measurements with
    that many photons per bead (see measure_beads) rather than exact PSFs.
    denoise_beads: position-aware imputers (CoordRegressor) also replace the
    bead rows with their prediction; mean / knn / iterative keep them as measured.
    bead_layout: where the beads sit (see place_beads); "random" is unchanged.
    beads_idx: explicit bead voxel indices (length `beads`); overrides bead_layout
    and draws nothing from `rng` for placement.
    """
    N_v = patches.shape[0]
    if not 1 <= beads < N_v:
        raise ValueError(f"beads must be in [1, {N_v - 1}], got {beads}")
    if beads_idx is None:
        beads_idx = place_beads(shape, beads, bead_layout, rng)
    elif len(beads_idx) != beads or len(np.unique(beads_idx)) != beads:
        raise ValueError("beads_idx must hold `beads` distinct voxel indices")
    rows_to_nuke = np.setdiff1d(np.arange(N_v), beads_idx)
    coords = np.stack(np.unravel_index(np.arange(N_v), shape), axis=1).astype(float)
    coords /= max(shape)

    P_nuked = patches.copy()
    P_nuked[beads_idx] = measure_beads(patches[beads_idx], bead_photons, rng)
    P_nuked[rows_to_nuke] = np.nan
    imp = IMPUTERS[method]()
    if denoise_beads and isinstance(imp, CoordRegressor):
        imp.replace_observed = True
    P_fixed = imp.fit_transform(np.hstack([coords, P_nuked]))[:, 2:]
    # PSFs are non-negative and sum to one
    P_fixed = np.clip(P_fixed, 0, None)
    total = P_fixed.sum(axis=1)
    dead = total <= 0
    if dead.any():  # nothing left after clipping: fall back to the mean measured bead PSF
        P_fixed[dead] = P_nuked[beads_idx].mean(axis=0)
        total[dead] = P_fixed[dead].sum(axis=1)
    P_fixed /= total[:, None]
    return P_nuked, P_fixed, rows_to_nuke


def score(truth, estimate):
    return ssim(truth, estimate, data_range=truth.max() - truth.min())


# %% Main


def simulate_scene(scale, psf_size, variable_psf, rng):
    """Test card, true PSF table, true H and the noisy measurement."""
    # %% Creating the test card image
    astro = rescale(color.rgb2gray(data.astronaut()), 1.0 / scale)
    shape = astro.shape
    if psf_size is None:
        psf_size = 7 if variable_psf else 3
    patches = psf_table(shape, make_psf_at(shape, variable_psf, psf_size))
    H = build_measurement_matrix(shape, patches)
    astro_blur = (H.T @ astro.ravel()).reshape(shape)

    # Add Noise to Image (additive and signal-independent; see docs/method.md)
    astro_noisy = astro_blur + (rng.poisson(lam=25, size=shape) - 10) / 255.
    return astro, shape, patches, H, astro_noisy


def run(scale=8.0, psf_size=None, variable_psf=False, beads=100, method="knn",
        max_iter=30, seed=0, outdir="output", verbose=False, bead_photons=None,
        denoise_beads=False):
    rng = np.random.default_rng(seed)
    astro, shape, patches, H, astro_noisy = simulate_scene(scale, psf_size, variable_psf, rng)
    print(f"Built measurement matrix ({np.prod(shape)} voxels).")

    # %% Begin RL matrix deconvolvution
    # Raw RL, no imputation: deconvolve with the true H
    astro_rl = deconvolve(H, astro_noisy, shape, max_iter, verbose)

    # Imputed H: deconvolve with an H rebuilt from `beads` measured PSFs
    P_nuked, P_fixed, rows_to_nuke = nuke_and_impute(patches, shape, beads, method, rng,
                                                     bead_photons, denoise_beads)
    H_fixed = build_measurement_matrix(shape, P_fixed)
    astro_rl_imputed = deconvolve(H_fixed, astro_noisy, shape, max_iter, verbose)

    results = {
        "ssim_noisy": score(astro, astro_noisy),
        "ssim_rl_true_H": score(astro, astro_rl),
        "ssim_rl_imputed_H": score(astro, astro_rl_imputed),
        "psf_rmse_imputed": float(np.sqrt(np.mean((P_fixed[rows_to_nuke]
                                                   - patches[rows_to_nuke])**2))),
        "psf_rmse_all": float(np.sqrt(np.mean((P_fixed - patches)**2))),
    }
    for key, val in results.items():
        print(f"{key:>20}: {val:.4f}")

    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=[6.4 * 2.5, 4.8])
    for a, img, title in zip(ax,
                             [astro, astro_noisy, astro_rl, astro_rl_imputed],
                             ["Raw", "Corrupted", "Recovered (true H)",
                              f"Recovered ({method}-imputed H, {beads} beads)"]):
        a.imshow(img, cmap="gray")
        a.set_title(title)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "simulate_demo.png"))

    fig, ax = plt.subplots(1, 3, figsize=[6.4 * 2, 4.8])
    for a, img, title in zip(ax, [patches, P_nuked, P_fixed],
                             ["PSF table", "PSF table (nuked)", "PSF table (imputed)"]):
        a.imshow(img, aspect="auto", interpolation="nearest")
        a.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "psf_table.png"))
    plt.close("all")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", type=float, default=8.0,
                   help="downscale factor for the 512x512 astronaut (8 -> 64x64)")
    p.add_argument("--psf-size", type=int, default=None,
                   help="PSF patch width in pixels (default 3 boxcar, 7 variable)")
    p.add_argument("--variable-psf", action="store_true",
                   help="Gaussian PSF that widens with distance from centre")
    p.add_argument("--beads", type=int, default=100, help="number of measured PSFs")
    p.add_argument("--imputer", choices=sorted(IMPUTERS), default="knn")
    p.add_argument("--max-iter", type=int, default=30, help="RL iterations")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="output")
    p.add_argument("--verbose", action="store_true", help="print RL residuals")
    p.add_argument("--bead-photons", type=float, default=None,
                   help="Poisson photons per bead PSF measurement (default: exact beads)")
    p.add_argument("--denoise-beads", action="store_true",
                   help="position-aware imputers also replace bead rows with their fit")
    a = p.parse_args(argv)
    return run(a.scale, a.psf_size, a.variable_psf, a.beads, a.imputer, a.max_iter,
               a.seed, a.outdir, a.verbose, a.bead_photons, a.denoise_beads)


if __name__ == "__main__":
    main()
