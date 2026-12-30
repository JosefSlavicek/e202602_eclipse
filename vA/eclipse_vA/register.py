"""Align all lights: find the shift that puts the corona of each onto the corona of the others.

  1. Merge all lights, of all exposure times, into one image with the shifts known so far.
     They start at 0.
  2. Compare each light with that image. If a light is a little off, it is too bright on one
     side of each corona streamer and too dark on the other. That tells how to correct its shift.
  3. Repeat until the shifts stop changing: with better shifts, the merged image gets sharper.

A previous version did complex pairwise registration, but in the end it was no better than this
simple approach. Another version also modeled rotation, but for our data that turned out not to
be necessary: shifts alone are enough.

For this to work, each light must start only a few pixels off, the mount has to follow the sun.

Positions are (i, j) = (row, column).
"""

import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from eclipse_vA.flatcal import cuda_device
from eclipse_vA.squares import distance_from, load_squares, merge_squares

# Shifts are measured up to this distance from the average moon center, in moon radii.
MAX_RADII = 3.3
# Corona structures of about these sizes are compared: finer ones are mostly noise, coarser
# ones say little about the shift.
FINE_SIGMA_PX = 3.0
COARSE_SIGMA_PX = 12.0
# Pixels of a light on its moon, or this close to its edge, are not compared.
COMPARE_MOON_MARGIN_PX = 5.0
# Blurs are unreliable next to masked pixels: at least this fraction of the coarse blur must come
# from unmasked ones.
MIN_UNMASKED = 0.98
# Pixels where a light should be fainter than this (white is 1) are too noisy to compare.
MIN_SIGNAL = 4e-4
# A light with fewer good pixels than this cannot be measured.
MIN_PIXELS = 5000
# The shifts are final when none changes by more than this in a round.
MAX_CHANGE_PX = 0.05
MAX_ROUNDS = 10


def _blur(img, sigma):
    n = int(3.5 * sigma) + 1
    x = torch.arange(-n, n + 1, device=img.device, dtype=img.dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    padded = F.pad(img[None, None], (n, n, n, n), mode="replicate")
    return F.conv2d(F.conv2d(padded, kernel.view(1, 1, 1, -1)), kernel.view(1, 1, -1, 1))[0, 0]


def _structures(img, mask):
    """Keep only structures between FINE_SIGMA_PX and COARSE_SIGMA_PX, ignoring masked pixels."""
    def smooth(sigma):
        return _blur(img * mask, sigma) / _blur(mask, sigma).clamp(min=1e-3)

    return smooth(FINE_SIGMA_PX) - smooth(COARSE_SIGMA_PX)


def _shift_error(light, shift, merged, known, near, device):
    """How far the light, moved by `shift`, still is from the merged image: (i, j) in pixels.

    `near` marks the pixels within MAX_RADII."""
    brightness, usable, _, distance = light.moved(shift, device)
    signal = merged * light.exposure_time       # what the light should have got
    # 1 for pixels that may be used at all; `good` below are those used for the fit.
    mask = (usable & known & (distance > COMPARE_MOON_MARGIN_PX) & (signal > MIN_SIGNAL)).float()

    # How much brighter the light is than the merged image, as a fraction of it.
    excess = torch.where(mask > 0, brightness / merged - 1, 0.0).clamp(-3, 3)
    excess = _structures(excess, mask).double()
    # If the light is off by a small (ei, ej), its brightness changes by minus (ei, ej) times the
    # slope of the image. As a fraction of the brightness, that is the slope of its logarithm.
    slope_i, slope_j = torch.gradient(_structures(torch.log(merged), mask))
    effects = -torch.stack([slope_i, slope_j], dim=-1).double()

    good = (mask > 0) & near & (_blur(mask, COARSE_SIGMA_PX) > MIN_UNMASKED)
    if int(good.sum()) < MIN_PIXELS:
        print(f"register: cannot measure the shift of {light.name}, too few good pixels")
        return np.zeros(2)
    effects, excess, signal = effects[good], excess[good], signal[good].double()

    # Least squares for excess = effects @ error. Brighter pixels have less relative noise.
    weight = signal
    for _ in range(4):
        A = torch.einsum("n,nk,nl->kl", weight, effects, effects)
        b = torch.einsum("n,nk,n->k", weight, effects, excess)
        error = torch.linalg.solve(A, b)
        # Next time without the pixels that fit badly.
        misfit = (excess - effects @ error).abs()
        weight = signal * (misfit < 3 * misfit.median())
    return error.cpu().numpy()


def register_lights(exposure_groups, lights_dir):
    """Set `shift` on every ImageInfo."""
    device = cuda_device()
    image_infos = [ii for t in sorted(exposure_groups) for ii in exposure_groups[t]]
    lights = load_squares(image_infos, lights_dir)
    center = np.mean([light.moon for light in lights], axis=0)
    near = distance_from(center, lights[0].brightness.shape, device) < (
        MAX_RADII * lights[0].moon_radius)

    shifts = np.zeros((len(lights), 2))
    for n in range(1, MAX_ROUNDS + 1):
        # The gains are not known yet. They hardly matter here: only structures are compared.
        merged, known = merge_squares(lights, shifts, np.ones(len(lights)), device)
        errors = np.array([
            _shift_error(light, shift, merged, known, near, device)
            for light, shift in zip(tqdm.tqdm(lights, desc=f"register, round {n}"), shifts)])
        new_shifts = shifts - errors
        # Only shifts relative to each other matter: keep their mean at 0.
        new_shifts -= new_shifts.mean(axis=0)
        change = np.abs(new_shifts - shifts).max()
        shifts = new_shifts
        print(f"register: round {n}, largest change {change:.2f} px")
        if change < MAX_CHANGE_PX:
            break
    else:
        raise RuntimeError(f"the shifts still change after {MAX_ROUNDS} rounds")

    for ii, shift in zip(image_infos, shifts):
        ii.shift = (float(shift[0]), float(shift[1]))
