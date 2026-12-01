import numpy as np
import pytest

import psf_field as pf
import simulate_demo as sd


def test_on_axis_psf_is_symmetric_airy_core():
    p = pf.pupil_psf(0.0, 0.0)
    np.testing.assert_allclose(p.sum(), 1.0)
    np.testing.assert_allclose(p, p.T, atol=1e-12)
    np.testing.assert_allclose(p, p[::-1, ::-1], atol=1e-12)
    d = pf.describe(p)
    assert d["centroid"] < 1e-9 and d["ellipticity"] < 1e-9


def test_off_axis_psf_changes_shape_not_just_width():
    corner = pf.describe(pf.pupil_psf(1.0, 2.0))
    assert corner["ellipticity"] > 0.25          # astigmatism
    assert corner["centroid"] > 0.3              # coma shifts the centroid


def test_corner_psf_mostly_fits_in_patch():
    # Energy of the full PSF that lands in the central 7x7 window
    big = pf.pupil_psf(1.0, 2.0, k=63)
    assert big[28:35, 28:35].sum() > 0.65


def test_astigmatism_axis_rotates_with_field_azimuth():
    # Coma off: the major axis must follow phi (pi/2 apart -> transposed PSFs)
    a = pf.pupil_psf(1.0, 0.0, w_coma=0.0, w_curv=0.0)
    b = pf.pupil_psf(1.0, np.pi / 2, w_coma=0.0, w_curv=0.0)
    np.testing.assert_allclose(a, b.T, atol=1e-10)


def test_field_is_off_centre_and_normalised():
    # axis (x, y) = (0.25, -0.2) on linspace(-1, 1, 64): col 40, row 25.5
    h, _ = pf.field_coords((64, 64))
    assert h.max() == pytest.approx(1.0)
    iy, ix = np.unravel_index(h.argmin(), h.shape)
    assert abs(iy - 25.5) <= 1 and abs(ix - 40) <= 1
    assert np.unravel_index(h.argmax(), h.shape) == (63, 0)  # farthest corner


def test_coma_points_away_from_axis_in_image_coords():
    # Built through make_psf_at_aberrated, so this checks the row/col convention
    psf_at = pf.make_psf_at_aberrated((64, 64))
    yy, xx = np.mgrid[:7, :7] - 3
    for (r, c), (sy, sx) in [((32, 63), (0, 1)), ((32, 0), (0, -1)),
                             ((63, 40), (1, 0)), ((0, 40), (-1, 0))]:
        p = psf_at((r, c))
        cy, cx = (p * yy).sum(), (p * xx).sum()
        assert cy * sy + cx * sx > 0.2  # centroid moves along the outward direction


def test_cli_aberrated_implies_variable_psf(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(sd, "run", lambda *a: seen.update(variable=a[2], field=a[-1]))
    sd.main(["--psf-field", "aberrated", "--outdir", str(tmp_path)])
    assert seen == {"variable": True, "field": "aberrated"}


def test_simulate_scene_aberrated_table_is_valid():
    rng = np.random.default_rng(0)
    _, shape, patches, H, _ = sd.simulate_scene(8.0, None, True, rng, psf_field="aberrated")
    assert patches.shape == (np.prod(shape), 49)
    assert (patches >= 0).all()
    np.testing.assert_allclose(patches.sum(axis=1), 1.0)
    # Off-axis: the PSF at the field minimum is the sharpest, not the one at the centre
    h, _ = pf.field_coords(shape)
    ell = lambda i: pf.describe(patches[i].reshape(7, 7))["ellipticity"]
    assert ell(h.argmin()) < 0.02 and ell(np.ravel_multi_index((32, 32), shape)) > ell(h.argmin())


def test_unknown_field_raises():
    with pytest.raises(ValueError):
        sd.make_psf_at((8, 8), True, 7, "zernike")
