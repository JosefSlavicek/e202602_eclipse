"""Smooth continuation of the corona into the moon disk, so the unsharp sees no limb step.

The unsharp boosts whatever `image - blur(image)` contains; a black moon makes that a full-height
step at the limb, which came out as a bright 1-px ring. Here the disk is filled before the unsharp
(and blanked again after it) with the biharmonic function that has the corona's value AND radial
slope on the limb at every angle. It is the smoothest such surface: no edges inside the disk, and
no kink at the limb. Angular detail of size s fades out within a depth of about s.

On a circle it is exact, no solver needed. For the angular harmonic m with limb value a_m and
slope b_m, at rho = r / R:   u_m = rho^m * (a_m + (1 - rho^2) * (m a_m - R b_m) / 2).
The area without data may be slightly non-circular (merge mode "per_frame"): then R = R(theta) and
rho = r / R(theta), which still matches value and slope and stays smooth.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

N_THETA = 8192


def hole_radius(mask, ci, cj, n_theta=N_THETA):
    """Outer radius of a star-shaped mask around (ci, cj) at every angle, smoothed over ~8 px, never
    less than the mask itself."""
    ii, jj = np.nonzero(mask)
    r, t = np.hypot(ii - ci, jj - cj), np.arctan2(ii - ci, jj - cj) % (2 * np.pi)
    n = int(2 * np.pi * r.max() / 2)                  # ~2 px wide sectors
    k = (t / (2 * np.pi) * n).astype(int) % n
    e = np.zeros(n)
    np.maximum.at(e, k, r)
    e = np.maximum(np.maximum(np.roll(e, 1), np.roll(e, -1)), e)
    e = gaussian_filter1d(e, 4.0, mode="wrap")
    lack = (r - np.interp(t * n / (2 * np.pi) - 0.5, np.arange(-1, n + 1), np.r_[e[-1], e, e[0]])).max()
    th = np.arange(n_theta) / n_theta * n - 0.5
    return np.interp(th, np.arange(-1, n + 1), np.r_[e[-1], e, e[0]]) + max(lack, 0.0)


def limb_value_and_slope(img, ci, cj, r0, band=(0.5, 7.0), smooth_px=1.0):
    """Per angle: straight-line fit of img over radii r0(theta) + band, evaluated at r0."""
    n_theta = len(r0)
    th = np.arange(n_theta) * 2 * np.pi / n_theta
    x = np.arange(band[0], band[1] + 1e-6, 0.5)[:, None]
    r = r0 + x
    P = map_coordinates(img.astype(np.float64), [ci + r * np.sin(th), cj + r * np.cos(th)],
                        order=1, mode="nearest")
    P = gaussian_filter1d(P, smooth_px * n_theta / (2 * np.pi * r0.mean()), axis=1, mode="wrap")
    xm = x.mean()
    slope = ((x - xm) * P).sum(0) / ((x - xm) ** 2).sum()
    return P.mean(0) - slope * xm, slope


def fill_moon_biharmonic(img, moon_mask, ci, cj):
    """Copy of img with moon_mask filled; pixels outside the mask are untouched.

    moon_mask must be star-shaped around (ci, cj), nearly circular and inside the frame."""
    r0 = hole_radius(moon_mask, ci, cj) + 1.0      # +1: bilinear samples must not touch masked pixels
    rx = r0.max()
    assert ci - rx > 8 and cj - rx > 8 and ci + rx < img.shape[0] - 9 and cj + rx < img.shape[1] - 9
    a, b = limb_value_and_slope(img, ci, cj, r0)
    n = len(a)
    m = np.arange(n // 2 + 1, dtype=np.float64)
    A, B = np.fft.rfft(a), np.fft.rfft(b * r0)
    rho_g = np.linspace(0.0, 1.0, int(np.ceil(2 * rx)) + 1)
    tab = np.empty((len(rho_g), n + 1), dtype=np.float64)
    for k, rho in enumerate(rho_g):
        tab[k, :n] = np.fft.irfft(rho ** m * (A + (1 - rho ** 2) * (m * A - B) / 2), n)
    tab[:, n] = tab[:, 0]
    ii, jj = np.nonzero(moon_mask)
    t = np.arctan2(ii - ci, jj - cj) % (2 * np.pi) * n / (2 * np.pi)
    rho = np.hypot(ii - ci, jj - cj) / np.interp(t, np.arange(n + 1), np.r_[r0, r0[0]])
    out = img.astype(np.float32, copy=True)
    out[ii, jj] = map_coordinates(tab, [rho / rho_g[1], t], order=1, mode="nearest")
    return out
