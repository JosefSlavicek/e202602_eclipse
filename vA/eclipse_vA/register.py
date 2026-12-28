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
from eclipse_vA.lightprep import load_light

# Only a square around the moon is used. This is half of its side, less if the image border is
# closer. It has to contain the circle below, and some space for the blurs.
HALF_SIDE_PX = 1100
# Shifts are measured up to this distance from the average moon center, in moon radii.
MAX_RADII = 3.3
# Corona structures of about these sizes are compared: finer ones are mostly noise, coarser
# ones say little about the shift.
FINE_SIGMA_PX = 3.0
COARSE_SIGMA_PX = 12.0
# The merged image does not use pixels of a light that are this close to its moon's edge.
MERGE_MOON_MARGIN_PX = 6.0
# The same when a light is compared with the merged image.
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


def _move(img, shift):
    """`img` moved by `shift`, bilinear, 0 where it comes from outside of the image."""
    H, W = img.shape
    i = torch.arange(H, device=img.device, dtype=torch.float32) - float(shift[0])
    j = torch.arange(W, device=img.device, dtype=torch.float32) - float(shift[1])
    # grid_sample wants (j, i), scaled to -1 .. 1.
    i, j = torch.meshgrid(2.0 * i / (H - 1) - 1.0, 2.0 * j / (W - 1) - 1.0, indexing="ij")
    return F.grid_sample(img[None, None], torch.stack([j, i], dim=-1)[None], mode="bilinear",
                         padding_mode="zeros", align_corners=True)[0, 0]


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


def _distance_from(center, size, device):
    """Distance of each pixel of the square from `center`."""
    x = torch.arange(size, device=device, dtype=torch.float32)
    return torch.hypot(x.view(-1, 1) - float(center[0]), x.view(1, -1) - float(center[1]))


class _Light:
    """One light, cut to the square that all lights share."""

    def __init__(self, lights_dir, ii, corner, size):
        square = np.s_[corner[0]:corner[0] + size, corner[1]:corner[1] + size]

        def load(name):
            return torch.from_numpy(load_light(lights_dir, ii, name)[square].copy())

        self.name = ii.path.name
        self.exposure_time = ii.exposure_time
        self.brightness = load("corrected") / ii.exposure_time      # per second
        self.usable = (~load("overburn")).float()
        self.weight = load("weight")
        self.moon = np.subtract(ii.moon[:2], corner)

    def moved(self, shift, moon_radius, device):
        """(brightness, usable, weight, distance from the moon's edge), moved by `shift`."""
        brightness, usable, weight = (
            _move(x.to(device), shift) for x in (self.brightness, self.usable, self.weight))
        distance = _distance_from(self.moon + shift, len(brightness), device) - moon_radius
        # After interpolation, 1 means that all pixels it came from were usable.
        return brightness, usable > 0.999, weight, distance


def _merge(lights, shifts, moon_radius, device):
    """The merged brightness, and a mask of where it is known."""
    total = weights = 0.0
    for light, shift in zip(lights, shifts):
        brightness, usable, weight, distance = light.moved(shift, moon_radius, device)
        weight = (weight * (usable & (distance > MERGE_MOON_MARGIN_PX))).double()
        weight = weight * light.exposure_time       # longer exposures are less noisy
        total = total + weight * brightness
        weights = weights + weight
    return (total / weights.clamp(min=1e-12)).float().clamp(min=1e-6), weights > 0


def _shift_error(light, shift, merged, known, near, moon_radius, device):
    """How far the light, moved by `shift`, still is from the merged image: (i, j) in pixels.

    `near` marks the pixels within MAX_RADII."""
    brightness, usable, _, distance = light.moved(shift, moon_radius, device)
    signal = merged * light.exposure_time       # what the light should have got
    # Pixels that may be used at all; `good` below are those used for the fit.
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
    moon_radius = float(np.median([ii.moon[2] for ii in image_infos]))
    center = np.mean([ii.moon[:2] for ii in image_infos], axis=0)
    to_border = min(*center, image_infos[0].height - center[0], image_infos[0].width - center[1])
    half = int(min(HALF_SIDE_PX, to_border - 1))
    corner = center.astype(int) - half

    lights = [_Light(lights_dir, ii, corner, 2 * half)
              for ii in tqdm.tqdm(image_infos, desc="load lights")]
    near = _distance_from(center - corner, 2 * half, device) < MAX_RADII * moon_radius

    shifts = np.zeros((len(lights), 2))
    for n in range(1, MAX_ROUNDS + 1):
        merged, known = _merge(lights, shifts, moon_radius, device)
        errors = np.array([
            _shift_error(light, shift, merged, known, near, moon_radius, device)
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
