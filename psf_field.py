"""Aberrated PSF field: PSF shape, not just width, changes across the field.

The radial field in simulate_demo (`make_psf_at(..., variable=True)`) is an
isotropic Gaussian whose width grows with radius, so every PSF is a scaled
copy of one shape and the field is radially symmetric about the image centre.
This module builds a harder field from a scalar pupil with Seidel aberrations
whose strength depends on field position:

    W(rho, theta; h, phi) = W_ast h^2 rho^2 cos^2(theta - phi)    astigmatism
                          + W_coma h  rho^3 cos(theta - phi)      coma
                          + W_curv h^2 rho^2                       field curvature

in waves, with pupil coordinates (rho, theta) and field position (h, phi)
measured from the optical axis (h normalised to 1 at the farthest corner).
The optical axis sits off the image centre (`axis`), so the field is not
symmetric about the image centre either.
PSF = |FFT(pupil * exp(2 pi i W))|^2, cropped to k x k and normalised.

Effect on the PSF: astigmatism stretches it along one axis that rotates with
the field azimuth phi; coma adds a one-sided tail pointing away from the axis
and shifts the centroid; field curvature blurs it isotropically. Near the axis
the PSF is a near-diffraction-limited Airy core.
"""

import numpy as np

# Coefficients are waves at the farthest corner (h = 1). Chosen so that the
# corner PSFs still keep about 70 % of their energy in a 7x7 patch (on axis: 90 %)
# while their ellipticity reaches 0.2-0.46 and their centroid moves 0.5-0.66 px.
# At a fixed h, ellipticity is higher on the diagonals than along the pixel
# axes: an artefact of the square crop and pixel grid, not of the optics.
DEFAULTS = dict(w_ast=0.5, w_coma=0.4, w_curv=0.1, axis=(0.25, -0.2),
                pupil_n=64, pupil_radius=16)


def pupil_psf(h, phi, k=7, w_ast=0.5, w_coma=0.4, w_curv=0.1, pupil_n=64,
              pupil_radius=16):
    """k x k PSF at normalised field height h in [0, 1] and azimuth phi (radians).

    pupil_n / pupil_radius sets the sampling: the Airy first zero falls at
    1.22 * pupil_n / (2 * pupil_radius) px, about 2.4 px at the defaults
    (in-focus Gaussian-equivalent sigma about 0.96 px).
    """
    y, x = (np.mgrid[:pupil_n, :pupil_n] - pupil_n / 2) / pupil_radius
    rho, theta = np.hypot(x, y), np.arctan2(y, x)
    inside = rho <= 1
    c = np.cos(theta - phi)
    W = w_ast * h**2 * rho**2 * c**2 + w_coma * h * rho**3 * c + w_curv * h**2 * rho**2
    field = np.where(inside, np.exp(2j * np.pi * W), 0)
    psf = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))) ** 2
    c0, r = pupil_n // 2, k // 2
    patch = psf[c0 - r:c0 - r + k, c0 - r:c0 - r + k]
    return patch / patch.sum()


def field_coords(shape, axis=(0.25, -0.2)):
    """Field height h and azimuth phi per voxel, image in [-1, 1]^2.

    axis is the optical axis (x, y) in the same units. h is divided by its
    maximum, so h = 1 at the corner farthest from the axis.
    """
    yy, xx = np.meshgrid(np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]),
                         indexing="ij")
    dx, dy = xx - axis[0], yy - axis[1]
    h = np.hypot(dx, dy)
    return h / h.max(), np.arctan2(dy, dx)


def make_psf_at_aberrated(shape, psf_size=7, **kw):
    """psf_at(coords) for simulate_demo.psf_table, with the aberrated field."""
    p = {**DEFAULTS, **kw}
    h, phi = field_coords(shape, p.pop("axis"))
    return lambda coords: pupil_psf(h[coords], phi[coords], psf_size, **p)


def describe(patch):
    """Centroid offset (px), Gaussian-equivalent widths along principal axes (px)
    and ellipticity 1 - minor/major, from second moments of a k x k patch."""
    k = patch.shape[0]
    yy, xx = np.mgrid[:k, :k] - (k - 1) / 2
    w = patch / patch.sum()
    cy, cx = (w * yy).sum(), (w * xx).sum()
    cov = np.array([[(w * (yy - cy) ** 2).sum(), (w * (yy - cy) * (xx - cx)).sum()],
                    [(w * (yy - cy) * (xx - cx)).sum(), (w * (xx - cx) ** 2).sum()]])
    minor, major = np.sqrt(np.linalg.eigvalsh(cov))
    return dict(centroid=float(np.hypot(cy, cx)), major=float(major), minor=float(minor),
                ellipticity=float(1 - minor / major))


def plot_field(path, shape=(64, 64), psf_size=7, grid=5):
    """Montage of true PSFs on a grid x grid lattice, radial vs aberrated field."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import simulate_demo as sd

    idx = np.linspace(0, shape[0] - 1, grid).round().astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, field in zip(axes, sd.PSF_FIELDS):
        psf_at = sd.make_psf_at(shape, True, psf_size, field)
        tiles = np.block([[psf_at((r, c)) / psf_at((r, c)).max() for c in idx] for r in idx])
        ax.imshow(tiles, cmap="magma", interpolation="nearest")
        for i in range(1, grid):
            ax.axhline(i * psf_size - 0.5, color="white", lw=0.6)
            ax.axvline(i * psf_size - 0.5, color="white", lw=0.6)
        ax.set_title(f"{field}: true PSF at a {grid}x{grid} lattice (each tile scaled to its peak)",
                     loc="left", fontsize=9.5, color="#1f1f1f")
        ax.axis("off")
    # Mark the optical axis of the aberrated field
    ax = axes[1]
    x0, y0 = DEFAULTS["axis"]
    # tile i is centred on pixel i * psf_size + psf_size // 2; field x in [-1, 1]
    to_px = lambda u: (u + 1) / 2 * (grid - 1) * psf_size + psf_size // 2
    ax.plot(to_px(x0), to_px(y0), "+", color="#00b894", ms=14, mew=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    plot_field(sys.argv[1] if len(sys.argv) > 1 else "output/psf_field.png")
