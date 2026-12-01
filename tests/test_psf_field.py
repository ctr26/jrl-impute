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
    centre, corner = pf.describe(pf.pupil_psf(0.0, 0.0)), pf.describe(pf.pupil_psf(1.0, 2.0))
    assert corner["ellipticity"] > 0.25          # astigmatism
    assert corner["centroid"] > 0.3              # coma shifts the centroid
    # A width-only change would keep ellipticity at zero: the radial field does
    radial = sd.make_psf_at((64, 64), True, 7, "radial")
    assert pf.describe(radial((0, 0)))["ellipticity"] < 1e-9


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
    h, _ = pf.field_coords((64, 64))
    assert h.max() == pytest.approx(1.0)
    iy, ix = np.unravel_index(h.argmin(), h.shape)
    assert (iy, ix) != (31, 31) and (iy, ix) != (32, 32)


def test_simulate_scene_aberrated_table_is_valid():
    rng = np.random.default_rng(0)
    _, shape, patches, H, _ = sd.simulate_scene(8.0, None, True, rng, psf_field="aberrated")
    assert patches.shape == (np.prod(shape), 49)
    assert (patches >= 0).all()
    np.testing.assert_allclose(patches.sum(axis=1), 1.0)
    # Not a radially symmetric field about the image centre
    flip = patches.reshape(*shape, 49)[::-1, ::-1]
    assert np.abs(flip - patches.reshape(*shape, 49)).max() > 1e-3


def test_unknown_field_raises():
    with pytest.raises(ValueError):
        sd.make_psf_at((8, 8), True, 7, "zernike")
