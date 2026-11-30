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
    """Imputer adaptor: X = [coords | patches with NaN rows] -> X with rows filled."""

    def __init__(self, model):
        self.model = model

    def fit_transform(self, X):
        coords, P = X[:, :2], X[:, 2:].copy()
        missing = np.isnan(P).any(axis=1)
        self.model.fit(coords[~missing], P[~missing])
        P[missing] = self.model.predict(coords[missing])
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


def gp_regressor():
    # Length scale in field widths. Starting the noise at 1e-6 trapped the
    # optimiser at sklearn's default lower bound (l = 1e-5, a poor local optimum
    # that predicts the mean); a 1e-3 start plus restarts finds l ~ 0.1-0.2.
    kernel = ConstantKernel(1.0) * RBF(length_scale=0.3) + WhiteKernel(1e-3, (1e-10, 1e-1))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=2, random_state=0)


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


def nuke_and_impute(patches, shape, beads, method, rng):
    """Keep `beads` random rows of the PSF table, NaN the rest, impute them.

    Voxel (row, col) coordinates are appended as always-observed features so
    position-aware imputers (everything except mean) can use them.
    """
    N_v = patches.shape[0]
    if not 1 <= beads < N_v:
        raise ValueError(f"beads must be in [1, {N_v - 1}], got {beads}")
    beads_idx = rng.choice(N_v, size=beads, replace=False)
    rows_to_nuke = np.setdiff1d(np.arange(N_v), beads_idx)
    coords = np.stack(np.unravel_index(np.arange(N_v), shape), axis=1).astype(float)
    coords /= max(shape)

    P_nuked = patches.copy()
    P_nuked[rows_to_nuke] = np.nan
    imp = IMPUTERS[method]()
    P_fixed = imp.fit_transform(np.hstack([coords, P_nuked]))[:, 2:]
    # PSFs are non-negative and sum to one
    P_fixed = np.clip(P_fixed, 0, None)
    total = P_fixed.sum(axis=1)
    dead = total <= 0
    if dead.any():  # nothing left after clipping: fall back to the mean bead PSF
        P_fixed[dead] = patches[beads_idx].mean(axis=0)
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
        max_iter=30, seed=0, outdir="output", verbose=False):
    rng = np.random.default_rng(seed)
    astro, shape, patches, H, astro_noisy = simulate_scene(scale, psf_size, variable_psf, rng)
    print(f"Built measurement matrix ({np.prod(shape)} voxels).")

    # %% Begin RL matrix deconvolvution
    # Raw RL, no imputation: deconvolve with the true H
    astro_rl = deconvolve(H, astro_noisy, shape, max_iter, verbose)

    # Imputed H: deconvolve with an H rebuilt from `beads` measured PSFs
    P_nuked, P_fixed, rows_to_nuke = nuke_and_impute(patches, shape, beads, method, rng)
    H_fixed = build_measurement_matrix(shape, P_fixed)
    astro_rl_imputed = deconvolve(H_fixed, astro_noisy, shape, max_iter, verbose)

    results = {
        "ssim_noisy": score(astro, astro_noisy),
        "ssim_rl_true_H": score(astro, astro_rl),
        "ssim_rl_imputed_H": score(astro, astro_rl_imputed),
        "psf_rmse_imputed": float(np.sqrt(np.mean((P_fixed[rows_to_nuke]
                                                   - patches[rows_to_nuke])**2))),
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
    a = p.parse_args(argv)
    return run(a.scale, a.psf_size, a.variable_psf, a.beads, a.imputer, a.max_iter,
               a.seed, a.outdir, a.verbose)


if __name__ == "__main__":
    main()
