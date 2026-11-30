import numpy as np
import pytest
import scipy.sparse
from scipy.signal import convolve2d as conv2

import richardson_lucy
import simulate_demo as sd


def test_forward_model_matches_conv2_for_asymmetric_psf():
    # H rows are per-voxel PSFs, so the forward operator is H.T
    rng = np.random.default_rng(0)
    shape = (9, 11)
    psf = rng.uniform(size=(3, 3))
    patches = np.tile(psf.ravel(), (np.prod(shape), 1))
    H = sd.build_measurement_matrix(shape, patches)
    x = rng.uniform(size=shape)
    np.testing.assert_allclose((H.T @ x.ravel()).reshape(shape), conv2(x, psf, "same"))


def test_rl_recovers_intensity_scale():
    # Regression for the old A.T*1 + 1 normalisation, which converged to x/2
    rng = np.random.default_rng(0)
    n = 200
    A = scipy.sparse.diags([0.25, 0.5, 0.25], [-1, 0, 1], shape=(n, n)).tocsr()
    x_true = rng.uniform(1, 2, n)
    x = richardson_lucy.matrix_reconstruction(A, A @ x_true, max_iter=2000,
                                              Rtol=0, verbose=False)
    assert np.mean(x[5:-5] / x_true[5:-5]) == pytest.approx(1.0, abs=0.02)


def test_rl_accepts_array_initial_guess():
    A = np.eye(4)
    b = np.array([1.0, 2.0, 3.0, 4.0])
    x = richardson_lucy.matrix_reconstruction(A, b, x0=np.ones(4), max_iter=5,
                                              verbose=False)
    np.testing.assert_allclose(x, b, rtol=1e-6)


def test_invariant_psf_imputation_is_exact():
    shape = (8, 8)
    patches = sd.psf_table(shape, lambda c: sd.psf_boxcar(3))
    _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, beads=5, method="knn",
                                           rng=np.random.default_rng(0))
    assert nuked.size == np.prod(shape) - 5
    np.testing.assert_allclose(P_fixed, patches, atol=1e-12)


def test_knn_beats_mean_for_variable_psf():
    shape = (16, 16)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=7))

    def rmse(method):
        _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, beads=40, method=method,
                                               rng=np.random.default_rng(0))
        return np.sqrt(np.mean((P_fixed[nuked] - patches[nuked]) ** 2))

    assert rmse("knn") < rmse("mean")


def test_run_smoke(tmp_path):
    res = sd.run(scale=16, beads=20, max_iter=5, outdir=str(tmp_path))
    assert set(res) == {"ssim_noisy", "ssim_rl_true_H", "ssim_rl_imputed_H",
                        "psf_rmse_imputed"}
    assert all(np.isfinite(v) for v in res.values())
    assert (tmp_path / "simulate_demo.png").exists()
    assert (tmp_path / "psf_table.png").exists()
