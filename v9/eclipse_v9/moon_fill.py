"""Smooth continuation of the corona into the moon disk, so the unsharp sees no limb step.

The unsharp boosts whatever `image - blur(image)` contains; a black moon makes that a full-height
step at the limb, which came out as a bright 1-px ring. Here the disk is filled before the unsharp
(and blanked again after it) with the biharmonic function that has the corona's value AND radial
slope on the limb at every angle. It is the smoothest such surface: no edges inside the disk, and
no kink at the limb. Angular detail of size s fades out within a depth of about s.

On a circle it is exact, no solver needed. For the angular harmonic m with limb value a_m and
slope b_m, at rho = r / R:   u_m = rho^m * (a_m + (1 - rho^2) * (m a_m - R b_m) / 2).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

N_THETA = 8192


def limb_value_and_slope(img, ci, cj, r0, band=(0.5, 7.0), smooth_px=1.0, n_theta=N_THETA):
    """Per angle: straight-line fit of img over radii r0 + band, evaluated at r0."""
    th = np.arange(n_theta) * 2 * np.pi / n_theta
    x = np.arange(band[0], band[1] + 1e-6, 0.5)[:, None]
    r = r0 + x
    P = map_coordinates(img.astype(np.float64), [ci + r * np.sin(th), cj + r * np.cos(th)],
                        order=1, mode="nearest")
    P = gaussian_filter1d(P, smooth_px * n_theta / (2 * np.pi * r0), axis=1, mode="wrap")
    xm = x.mean()
    slope = ((x - xm) * P).sum(0) / ((x - xm) ** 2).sum()
    return P.mean(0) - slope * xm, slope


def fill_moon_biharmonic(img, moon_mask, ci, cj, moon_r):
    """Copy of img with moon_mask filled; pixels outside the mask are untouched.

    moon_mask must be the disk r <= moon_r around (ci, cj), entirely inside the frame."""
    r0 = float(moon_r) + 1.0               # +1: bilinear samples must not touch masked pixels
    assert ci - r0 > 8 and cj - r0 > 8 and ci + r0 < img.shape[0] - 9 and cj + r0 < img.shape[1] - 9
    a, b = limb_value_and_slope(img, ci, cj, r0)
    n = len(a)
    m = np.arange(n // 2 + 1, dtype=np.float64)
    A, B = np.fft.rfft(a), np.fft.rfft(b) * r0
    rg = np.linspace(0.0, r0, int(np.ceil(2 * r0)) + 1)
    tab = np.empty((len(rg), n + 1), dtype=np.float64)
    for k, rho in enumerate(rg / r0):
        tab[k, :n] = np.fft.irfft(rho ** m * (A + (1 - rho ** 2) * (m * A - B) / 2), n)
    tab[:, n] = tab[:, 0]
    ii, jj = np.nonzero(moon_mask)
    r = np.hypot(ii - ci, jj - cj)
    t = np.arctan2(ii - ci, jj - cj) % (2 * np.pi)
    out = img.astype(np.float32, copy=True)
    out[ii, jj] = map_coordinates(tab, [r / rg[1], t * n / (2 * np.pi)], order=1, mode="nearest")
    return out
