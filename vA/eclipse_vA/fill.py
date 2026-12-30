"""Continue the corona smoothly where something hides it: the moon or a prominence.

Images are (H, W) numpy arrays, in practice a square around the moon. They hold ln(brightness),
here just called brightness.

Positions are (i, j) = (row, column).
"""

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

# fill_moon works with this many angles.
N_ANGLES = 8192


def fill_patches(img, patches, known):
    """Replace patches of an image by the smoothest surface that fits around them.

    img:      (H, W) float64 array
    patches:  (H, W) bool array, True where to fill
    known:    (H, W) bool array, True where `img` may be used; pixels in neither mask are ignored
    returns:  (H, W) float64 array, `img` with the patches filled

    Smooth means that the brightness has no bends: along each row and column, for neighbors
    a, b, c, the value a - 2b + c should be 0. These are linear equations for the unknown pixels,
    solved by least squares.
    """
    n_unknown = int(patches.sum())
    if n_unknown == 0:
        return img
    unknown_number = np.full(img.shape, -1)     # of the unknown pixels: 0, 1, 2, ...
    unknown_number[patches] = np.arange(n_unknown)
    usable = patches | known
    near = binary_dilation(patches)             # the patches and their direct neighbors

    # The matrix entries: in which equation, for which unknown pixel, and its factor.
    in_equation, for_unknown, factors, right_sides = [], [], [], []
    n_equations = 0
    for di, dj in ((1, 0), (0, 1)):
        # (i, j) is b, the pixel in the middle. All three must be usable.
        i, j = np.nonzero(near & usable & np.roll(usable, (di, dj), (0, 1))
                          & np.roll(usable, (-di, -dj), (0, 1)))
        right_side = np.zeros(len(i))
        for ni, nj, factor in ((i, j, -2.0), (i + di, j + dj, 1.0), (i - di, j - dj, 1.0)):
            unknown = unknown_number[ni, nj] >= 0
            in_equation.append(n_equations + np.nonzero(unknown)[0])
            for_unknown.append(unknown_number[ni, nj][unknown])
            factors.append(np.full(unknown.sum(), factor))
            right_side[~unknown] -= factor * img[ni, nj][~unknown]
        right_sides.append(right_side)
        n_equations += len(i)

    A = coo_matrix(
        (np.concatenate(factors), (np.concatenate(in_equation), np.concatenate(for_unknown))),
        shape=(n_equations, n_unknown)).tocsr()
    normal = (A.T @ A).tolil()
    normal.setdiag(normal.diagonal() + 1e-9)    # so that it can always be solved
    filled = img.copy()
    filled[patches] = spsolve(normal.tocsc(), A.T @ np.concatenate(right_sides))
    return filled


def _mask_radius(mask, center):
    """Radius of a round mask in each direction. A mask made of pixels is not perfectly round.

    mask:     (H, W) bool array, True inside
    center:   (i, j), floats in pixels
    returns:  (N_ANGLES,) float64 array, in pixels, never less than the mask itself
    """
    i, j = np.nonzero(mask)
    r = np.hypot(i - center[0], j - center[1])
    turn = np.arctan2(i - center[0], j - center[1]) % (2 * np.pi) / (2 * np.pi)       # 0 .. 1

    # The largest radius in each of n sectors, about 2 px wide, and its two neighbors.
    n = int(2 * np.pi * r.max() / 2)
    largest = np.zeros(n)
    np.maximum.at(largest, (turn * n).astype(int) % n, r)
    largest = np.maximum(np.maximum(np.roll(largest, 1), np.roll(largest, -1)), largest)
    largest = gaussian_filter1d(largest, 4.0, mode="wrap")

    def at(turn):
        return np.interp(turn * n - 0.5, np.arange(-1, n + 1),
                         np.r_[largest[-1], largest, largest[0]])

    # The blur made it smaller in places. Enlarge it everywhere by the most that is missing.
    return at(np.arange(N_ANGLES) / N_ANGLES) + max((r - at(turn)).max(), 0.0)


def fill_moon(img, mask, center):
    """Fill the moon with a continuation of the corona.

    img:      (H, W) float32 array
    mask:     (H, W) bool array, True on the moon, a round area
    center:   (i, j) of the moon, floats in pixels
    returns:  (H, W) float32 array, `img` with the mask filled

    At each angle it starts with the brightness and slope that the corona has at the edge, and
    gets smoother towards the center: the finer a structure, the sooner it fades out.

    This is the so-called biharmonic function, the smoothest one that fits. On a disk it has a
    simple formula: write brightness a and slope b at the edge as sums of waves around the
    circle. The wave with m periods then continues to r = rho * radius as
        rho^m * (a + (1 - rho^2) * (m * a - radius * b) / 2)
    """
    edge = _mask_radius(mask, center) + 1.0     # + 1, because interpolation uses neighbors
    angles = np.arange(N_ANGLES) * 2 * np.pi / N_ANGLES

    # Brightness and slope at the edge: at each angle, a straight line fitted to 0.5 .. 7 px.
    outside = np.arange(0.5, 7.01, 0.5)[:, None]
    r = edge + outside
    samples = map_coordinates(img.astype(np.float64), [center[0] + r * np.sin(angles),
                                                       center[1] + r * np.cos(angles)], order=1)
    sigma_px = 1.0
    samples = gaussian_filter1d(samples, sigma_px * N_ANGLES / (2 * np.pi * edge.mean()), axis=1,
                                mode="wrap")
    x = outside - outside.mean()
    slope = (x * samples).sum(axis=0) / (x ** 2).sum()
    brightness = samples.mean(axis=0) - slope * outside.mean()

    # Calculate the filling as a polar image: one row per rho, one column per angle.
    # a and radius_b are `a` and `radius * b` of the formula, for each m.
    a, radius_b = np.fft.rfft(brightness), np.fft.rfft(slope * edge)
    m = np.arange(len(a))
    rhos = np.linspace(0.0, 1.0, int(np.ceil(2 * edge.max())) + 1)
    polar = np.array([
        np.fft.irfft(rho ** m * (a + (1 - rho ** 2) * (m * a - radius_b) / 2)) for rho in rhos])
    polar = np.c_[polar, polar[:, 0]]           # close the circle

    # Look up each pixel of the mask in it.
    i, j = np.nonzero(mask)
    column = np.arctan2(i - center[0], j - center[1]) % (2 * np.pi) * N_ANGLES / (2 * np.pi)
    rho = (np.hypot(i - center[0], j - center[1])
           / np.interp(column, np.arange(N_ANGLES + 1), np.r_[edge, edge[0]]))
    row = rho * (len(rhos) - 1)
    filled = img.astype(np.float32)
    filled[mask] = map_coordinates(polar, [row, column], order=1, mode="nearest")
    return filled
