import numpy as np
import pytest
import scipy.sparse
from scipy.signal import convolve2d as conv2

import richardson_lucy
import simulate_demo as sd


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_forward_model_matches_conv2_for_asymmetric_psf(k):
    # H rows are per-voxel PSFs, so the forward operator is H.T
    rng = np.random.default_rng(0)
    shape = (9, 11)
    psf = rng.uniform(size=(k, k))
    patches = np.tile(psf.ravel(), (np.prod(shape), 1))
    H = sd.build_measurement_matrix(shape, patches)
    x = rng.uniform(size=shape)
    np.testing.assert_allclose((H.T @ x.ravel()).reshape(shape), conv2(x, psf, "same"))


def test_rows_of_H_match_per_voxel_conv2():
    # Variable patches: row i must equal conv2(delta_i, patch_i, 'same')
    rng = np.random.default_rng(1)
    shape, k = (6, 7), 4
    patches = rng.uniform(size=(np.prod(shape), k * k))
    H = sd.build_measurement_matrix(shape, patches).toarray()
    for i in range(np.prod(shape)):
        delta = np.zeros(shape)
        delta[np.unravel_index(i, shape)] = 1
        np.testing.assert_allclose(H[i], conv2(delta, patches[i].reshape(k, k), "same").ravel())


def test_deconvolve_uses_transpose():
    # With an asymmetric PSF, RL with H.T must beat RL with H
    rng = np.random.default_rng(0)
    shape = (24, 24)
    psf = np.zeros((5, 5))
    psf[2, 2:] = [0.4, 0.3, 0.3]  # smear to one side only
    patches = np.tile(psf.ravel(), (np.prod(shape), 1))
    H = sd.build_measurement_matrix(shape, patches)
    x = rng.uniform(0.2, 1.0, shape)
    y = conv2(x, psf, "same")
    err_good = np.abs(sd.deconvolve(H, y, shape, 200) - x).mean()
    err_bad = np.abs(sd.deconvolve(H.T.tocsr(), y, shape, 200) - x).mean()
    assert err_good < 0.5 * err_bad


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


@pytest.mark.parametrize("beads", [0, 64])
def test_nuke_rejects_bad_bead_count(beads):
    shape = (8, 8)
    patches = sd.psf_table(shape, lambda c: sd.psf_boxcar(3))
    with pytest.raises(ValueError):
        sd.nuke_and_impute(patches, shape, beads, "mean", np.random.default_rng(0))


def test_imputed_rows_are_valid_psfs_for_all_imputers():
    shape = (12, 12)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=5))
    for method in sd.IMPUTERS:
        _, P_fixed, _ = sd.nuke_and_impute(patches, shape, beads=10, method=method,
                                           rng=np.random.default_rng(0))
        assert np.all(np.isfinite(P_fixed)) and np.all(P_fixed >= 0)
        np.testing.assert_allclose(P_fixed.sum(axis=1), 1)


def test_zero_sum_rows_fall_back_to_mean_bead_psf(monkeypatch):
    class Negative:  # imputer that returns all-negative patches
        def fit_transform(self, X):
            out = X.copy()
            out[np.isnan(out)] = -1.0
            return out

    monkeypatch.setitem(sd.IMPUTERS, "neg", Negative)
    shape = (6, 6)
    patches = sd.psf_table(shape, lambda c: sd.psf_boxcar(3))
    _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, 3, "neg", np.random.default_rng(0))
    np.testing.assert_allclose(P_fixed[nuked], patches[nuked])


def test_run_variable_psf_iterative(tmp_path):
    res = sd.run(scale=16, variable_psf=True, beads=20, method="iterative", max_iter=5,
                 outdir=str(tmp_path))
    assert all(np.isfinite(v) for v in res.values())


def test_run_smoke(tmp_path):
    res = sd.run(scale=16, beads=20, max_iter=5, outdir=str(tmp_path))
    assert set(res) >= {"ssim_noisy", "ssim_rl_true_H", "ssim_rl_imputed_H",
                        "psf_rmse_imputed"}
    assert all(np.isfinite(v) for v in res.values())
    assert (tmp_path / "simulate_demo.png").exists()
    assert (tmp_path / "psf_table.png").exists()


@pytest.mark.parametrize("method", list(sd.IMPUTERS))
def test_bead_rows_survive_imputation(method):
    # Measured PSFs must never be overwritten by the imputer
    shape = (16, 16)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=5))
    _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, beads=20, method=method,
                                           rng=np.random.default_rng(0))
    beads_idx = np.setdiff1d(np.arange(len(patches)), nuked)
    np.testing.assert_allclose(P_fixed[beads_idx], patches[beads_idx], atol=1e-12)


def test_rbf_beats_knn_on_average():
    shape = (32, 32)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=7))

    def rmse(method, seed):
        _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, beads=60, method=method,
                                               rng=np.random.default_rng(seed))
        return np.sqrt(np.mean((P_fixed[nuked] - patches[nuked]) ** 2))

    seeds = range(3)
    assert np.mean([rmse("rbf", s) for s in seeds]) < 0.7 * np.mean([rmse("knn", s) for s in seeds])


@pytest.mark.parametrize("method", ["rbf", "pca_rbf"])
def test_rbf_falls_back_to_mean_with_too_few_beads(method):
    shape = (8, 8)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=3))
    _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, beads=2, method=method,
                                           rng=np.random.default_rng(0))
    beads_idx = np.setdiff1d(np.arange(len(patches)), nuked)
    np.testing.assert_allclose(P_fixed[nuked], np.tile(patches[beads_idx].mean(0), (len(nuked), 1)))


def test_pca_rbf_is_projection_of_rbf():
    # RBF interpolation is linear in the data, so interpolating PC scores equals
    # projecting the RBF-interpolated patches onto the PCA subspace.
    rng = np.random.default_rng(0)
    coords = rng.uniform(size=(40, 2))
    P = rng.uniform(size=(40, 9))
    query = rng.uniform(size=(15, 2))
    pr = sd.PCARegressor(n_components=3).fit(coords, P)
    direct = sd.RBFRegressor().fit(coords, P).predict(query)
    projected = pr.pca.inverse_transform(pr.pca.transform(direct))
    np.testing.assert_allclose(pr.predict(query), projected, atol=1e-10)


def test_sweep_smoke(tmp_path):
    import sweep
    summary = sweep.main(["--seeds", "1", "--beads", "20", "40", "--imputers", "mean", "rbf",
                          "--max-iter", "3", "--outdir", str(tmp_path)])
    assert set(summary.imputer) == {"mean", "rbf"} and len(summary) == 4
    for name in ("sweep_raw.csv", "sweep_summary.csv", "sweep_tables.md", "sweep.png"):
        assert (tmp_path / name).exists()


def test_merge_identical_groups_only_coinciding_series():
    import pandas as pd
    import sweep
    names = list(sd.IMPUTERS)[:3]
    rows = [dict(imputer=m, beads=b, psf_rmse_gmean=v, ssim_mean=v)
            for m, v in zip(names, [1.0, 1.001, 2.0]) for b in (10, 20)]
    # passed in reverse: grouping and order still follow IMPUTERS
    assert sweep.merge_identical(pd.DataFrame(rows), names[::-1]) == [names[:2], names[2:]]


# %% Noisy bead PSFs


def test_measure_beads_exact_and_noisy():
    shape = (8, 8)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=5))
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    np.testing.assert_array_equal(sd.measure_beads(patches, None, rng), patches)
    assert rng.bit_generator.state == state  # exact beads draw nothing
    noisy = sd.measure_beads(patches, 1e3, rng)
    np.testing.assert_allclose(noisy.sum(axis=1), 1)
    assert np.all(noisy >= 0) and not np.allclose(noisy, patches)
    # Poisson error shrinks like 1/sqrt(photons)
    err = [np.sqrt(np.mean((sd.measure_beads(patches, n, np.random.default_rng(1)) - patches) ** 2))
           for n in (1e2, 1e4)]
    assert 5 < err[0] / err[1] < 20
    # zero photons: every bead falls back to a uniform, valid PSF
    np.testing.assert_allclose(sd.measure_beads(patches, 0.0, rng), 1 / patches.shape[1])


def test_noisy_beads_kept_as_measured_unless_denoised():
    shape = (16, 16)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=5))
    kw = dict(shape=shape, beads=30, bead_photons=500.0)
    P_meas, P_keep, nuked = sd.nuke_and_impute(patches, method="gp",
                                               rng=np.random.default_rng(0), **kw)
    beads_idx = np.setdiff1d(np.arange(len(patches)), nuked)
    # Bead rows are the noisy measurement, not the truth, and survive as measured
    assert not np.allclose(P_meas[beads_idx], patches[beads_idx])
    np.testing.assert_allclose(P_keep[beads_idx], P_meas[beads_idx], atol=1e-12)
    # Denoising replaces them with the GP fit, which is closer to the truth
    _, P_den, _ = sd.nuke_and_impute(patches, method="gp", rng=np.random.default_rng(0),
                                     denoise_beads=True, **kw)
    err = lambda P: np.sqrt(np.mean((P[beads_idx] - patches[beads_idx]) ** 2))
    assert err(P_den) < 0.8 * err(P_keep)
    # Non-coordinate imputers ignore the switch
    _, a, _ = sd.nuke_and_impute(patches, method="knn", rng=np.random.default_rng(0), **kw)
    _, b, _ = sd.nuke_and_impute(patches, method="knn", rng=np.random.default_rng(0),
                                 denoise_beads=True, **kw)
    np.testing.assert_array_equal(a, b)


def test_gp_does_not_collapse_to_mean_with_noisy_beads():
    # Regression: per-pixel normalisation + unbounded length scale made the GP
    # predict the mean patch as soon as beads were noisy.
    shape = (24, 24)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=7))

    def rmse(method):
        _, P, _ = sd.nuke_and_impute(patches, shape, 60, method, np.random.default_rng(0),
                                     bead_photons=1e3)
        return np.sqrt(np.mean((P - patches) ** 2))

    assert rmse("gp") < 0.5 * rmse("mean")


def test_noise_sweep_smoke(tmp_path):
    import sweep_noise
    summary = sweep_noise.main(["--seeds", "1", "--beads", "20", "--photons", "1e3", "exact",
                                "--imputers", "mean", "gp", "--max-iter", "3",
                                "--outdir", str(tmp_path)])
    assert len(summary) == 2 * 2 * 2  # denoise x imputer x photons
    for name in ("noise_raw.csv", "noise_summary.csv", "noise_tables.md", "noise.png"):
        assert (tmp_path / name).exists()


def test_denoise_switch_per_imputer_and_paired_bead_locations():
    shape = (16, 16)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=5))

    def run(method, photons, denoise):
        return sd.nuke_and_impute(patches, shape, 30, method, np.random.default_rng([0, 30]),
                                  photons, denoise)

    # Exact interpolation is unchanged by refitting; smoothing models change bead rows
    np.testing.assert_allclose(run("rbf", 500.0, False)[1], run("rbf", 500.0, True)[1], atol=1e-8)
    for method in ("poly", "pca_rbf"):
        assert not np.allclose(run(method, 500.0, False)[1], run(method, 500.0, True)[1])
    # Bead locations are shared across photon levels (as sweep_noise relies on)
    nuked = [run("mean", p, False)[2] for p in (None, 1e2, 1e4)]
    for n in nuked[1:]:
        np.testing.assert_array_equal(n, nuked[0])


# %% Camera noise on beads and CV-tuned RBF smoothing


def test_camera_noise_defaults_match_photon_only_and_add_noise():
    shape = (8, 8)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=5))
    a = sd.measure_beads(patches, 1e3, np.random.default_rng(0))
    b = sd.measure_beads(patches, 1e3, np.random.default_rng(0), background=0.0, read_noise=0.0)
    np.testing.assert_array_equal(a, b)  # zero camera noise reproduces the photon-only draws

    def rmse(**kw):
        return np.mean([np.sqrt(np.mean((sd.measure_beads(patches, 1e3, np.random.default_rng(s), **kw)
                                         - patches) ** 2)) for s in range(20)])

    base, bg, rn = rmse(), rmse(background=40.0), rmse(read_noise=7.0)
    assert bg > 1.3 * base and rn > 1.3 * base
    # Known-offset subtraction is unbiased: the mean measurement converges to the truth
    mean = np.mean([sd.measure_beads(patches, 1e3, np.random.default_rng(s), background=10.0,
                                     read_noise=2.0) for s in range(400)], axis=0)
    assert np.abs(mean - patches).max() < 0.1 * patches.max()
    meas = sd.measure_beads(patches, 1e3, np.random.default_rng(0), background=10.0)
    np.testing.assert_allclose(meas.sum(axis=1), 1)
    assert (meas < 0).any()  # unclipped: pixels below the background stay negative


def test_imputed_rows_valid_with_camera_noise():
    shape = (16, 16)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=5))
    for method in sd.IMPUTERS:
        _, P, _ = sd.nuke_and_impute(patches, shape, 30, method, np.random.default_rng(0),
                                     bead_photons=100.0, background=10.0, read_noise=2.0)
        assert np.all(P >= 0)
        np.testing.assert_allclose(P.sum(axis=1), 1)


def test_rbf_cv_picks_exact_for_exact_beads_and_smooths_noisy_ones():
    shape = (24, 24)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, variable=True, psf_size=7))

    def fit(photons, method):
        imp = sd.IMPUTERS[method]()
        _, P, _ = sd.nuke_and_impute(patches, shape, 80, method, np.random.default_rng(0),
                                     bead_photons=photons, denoise_beads=True)
        return P, np.sqrt(np.mean((P - patches) ** 2))

    P_exact, _ = fit(None, "rbf_cv")
    np.testing.assert_allclose(P_exact, fit(None, "rbf")[0], atol=1e-6)
    _, e_cv = fit(1e3, "rbf_cv")
    _, e_rbf = fit(1e3, "rbf")
    assert e_cv < 0.8 * e_rbf
    reg = sd.RBFCVRegressor()
    rng = np.random.default_rng(1)
    coords = rng.random((60, 2))
    clean = np.sin(3 * coords[:, :1]) + coords[:, 1:]
    reg.fit(coords, clean + 0.3 * rng.standard_normal(clean.shape))
    assert reg.smoothing > 0 and len(reg.cv_err) == len(reg.GRID)
    # Too few beads to cross-validate: exact fit, no crash
    assert sd.RBFCVRegressor().fit(coords[:4], clean[:4]).smoothing == 0.0


def test_noise_sweep_camera_prefix(tmp_path):
    import sweep_noise
    summary = sweep_noise.main(["--seeds", "1", "--beads", "20", "--photons", "1e3",
                                "--imputers", "rbf_cv", "--max-iter", "3", "--background", "5",
                                "--read-noise", "1", "--prefix", "cam", "--outdir", str(tmp_path)])
    assert (summary.background == 5).all() and (summary.read_noise == 1).all()
    for name in ("cam_raw.csv", "cam_summary.csv", "cam_tables.md", "cam.png"):
        assert (tmp_path / name).exists()
