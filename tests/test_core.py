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


@pytest.mark.parametrize("layout", sd.BEAD_LAYOUTS)
def test_place_beads_distinct_and_in_region(layout):
    shape = (32, 32)
    idx = sd.place_beads(shape, 60, layout, np.random.default_rng(0))
    assert len(idx) == 60 and len(np.unique(idx)) == 60
    assert idx.min() >= 0 and idx.max() < 32 * 32
    yy, xx = np.meshgrid(np.linspace(-1, 1, 32), np.linspace(-1, 1, 32), indexing="ij")
    r = np.sqrt(xx**2 + yy**2).ravel()[idx]
    if layout == "centre":
        assert r.max() <= 0.5
    if layout == "edge":
        assert r.min() >= 0.8


def test_random_layout_matches_original_draw():
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    np.testing.assert_array_equal(sd.place_beads((16, 16), 20, "random", rng_a),
                                  rng_b.choice(256, size=20, replace=False))


def test_grid_layout_covers_field():
    idx = sd.place_beads((64, 64), 64, "grid", np.random.default_rng(0))
    rows, cols = np.unravel_index(idx, (64, 64))
    # 8x8 lattice: every 8-pixel band holds exactly 8 beads
    assert np.all(np.bincount(rows // 8, minlength=8) == 8)
    assert np.all(np.bincount(cols // 8, minlength=8) == 8)


def test_region_layout_rejects_too_many_beads():
    with pytest.raises(ValueError):
        sd.place_beads((8, 8), 60, "centre", np.random.default_rng(0))


def test_sweep_layout_smoke(tmp_path):
    import sweep_layout
    s = sweep_layout.main(["layout", "--seeds", "1", "--beads", "20", "--layouts", "grid",
                           "edge", "--imputers", "mean", "rbf", "--outdir", str(tmp_path)])
    assert set(s.layout) == {"grid", "edge"} and (tmp_path / "layout.png").exists()
    s = sweep_layout.main(["size", "--seeds", "1", "--beads", "20", "--sizes", "64",
                           "--imputers", "rbf", "--outdir", str(tmp_path)])
    assert len(s) == 1 and (tmp_path / "size_tables.md").exists()


@pytest.mark.parametrize("layout", ["random", "clustered", "centre", "edge"])
def test_bead_sets_nested_and_subset_stable(layout):
    import sweep_layout
    full = sweep_layout.bead_sets((32, 32), [10, 40], layout, seed=1)
    np.testing.assert_array_equal(full[10], full[40][:10])
    # Seeded by position in BEAD_LAYOUTS, not in the requested list
    again = sweep_layout.bead_sets((32, 32), [10, 40], layout, seed=1)
    np.testing.assert_array_equal(full[40], again[40])


@pytest.mark.parametrize("beads", [50, 61, 200])
def test_grid_non_square_counts(beads):
    idx = sd.place_beads((64, 64), beads, "grid", np.random.default_rng(0))
    assert len(np.unique(idx)) == beads


def test_clustered_is_clustered():
    shape = (64, 64)
    rows, cols = np.unravel_index(sd.place_beads(shape, 100, "clustered",
                                                 np.random.default_rng(0)), shape)
    rr, rc = np.unravel_index(sd.place_beads(shape, 100, "random",
                                             np.random.default_rng(0)), shape)
    # Index of dispersion of counts in 8x8 blocks: about 1 for random, far above for clusters
    disp = lambda r, c: np.var(np.bincount((r // 8) * 8 + c // 8, minlength=64)) / (100 / 64)
    assert disp(rows, cols) > 3 * disp(rr, rc)


def test_snap_unique_ties_have_no_direction():
    rng = np.random.default_rng(0)
    pts = np.full((400, 2), 0.5)  # every point on one voxel: all but one must move
    rc = np.stack(np.unravel_index(sd._snap_unique(pts, (64, 64), rng), (64, 64)), 1)
    shift = rc - np.array([32, 32])
    assert abs(shift[:, 0].mean()) < 0.5 and abs(shift[:, 1].mean()) < 0.5


def test_nuke_and_impute_explicit_beads_are_kept():
    shape = (16, 16)
    patches = sd.psf_table(shape, sd.make_psf_at(shape, True, 5))
    idx = np.array([3, 40, 77, 120, 200])
    _, P_fixed, nuked = sd.nuke_and_impute(patches, shape, 5, "rbf", None, beads_idx=idx)
    np.testing.assert_allclose(P_fixed[idx], patches[idx], atol=1e-12)
    assert set(np.setdiff1d(np.arange(256), nuked)) == set(idx)
