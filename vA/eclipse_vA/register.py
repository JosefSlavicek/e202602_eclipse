"""Align two lights: find the shift and rotation that put the corona of one onto the other.

  1. Clean both images, so that only the fine structure of the corona remains
     (`clean_image`).
  2. Try a grid of shifts and rotations and keep the best one. Repeat around it with
     finer steps (`align_pair`).

Both lights must have the same exposure time, because their brightness is compared directly.
The mount follows the sun, so the corona usually moves by only a few pixels between lights, and
the search starts from no shift and no rotation.

A transform is (shift_i, shift_j, angle_deg): rotate the image by `angle_deg` around the image
center (H / 2, W / 2), clockwise on the screen, then shift it by (shift_i, shift_j) pixels.

Positions are (i, j) = (row, column).
"""

import itertools
import math

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

# Prominences are much brighter than the corona. Brightness is clipped at this quantile of the
# brightest ring around the moon.
CLIP_QUANTILE = 0.9
# This many of the lowest frequencies around the moon are removed. That leaves only structures
# narrower than about 360 / 16 = 22 degrees.
N_LOW_FREQUENCIES = 16
# The moon's radius, and its distance from the image border, must be larger than this.
MIN_MARGIN_PX = 32

# The moon moves over the corona by at most this fraction of its radius per second.
MOON_DRIFT_PER_SEC = 0.001
# The search runs in rounds with ever smaller steps, until they move pixels by less than this.
MIN_STEP_PX = 0.1
FIRST_ANGLE_STEP_DEG = 0.5
# Each round tries these multiples of the step around the best, for both shifts and the angle.
GRID = (-2, -1, 0, 1, 2)
# Coarse steps would jump over the match of fine structure, so those rounds compare blurred
# images. Rounds with steps below SHARP_STEP_PX compare sharp ones.
SHARP_STEP_PX = 2
MAX_BLUR_SIGMA = 8
# Wider blurs are cut off at this width.
MAX_BLUR_KERNEL_PX = 17


def _sample(img, i, j):
    """Values of `img` at fractional positions (i, j), bilinear, 0 outside of the image."""
    H, W = img.shape
    grid = torch.stack([2.0 * j / (W - 1) - 1.0, 2.0 * i / (H - 1) - 1.0], dim=-1)
    return F.grid_sample(img[None, None], grid[None], mode="bilinear", padding_mode="zeros",
                         align_corners=True)[0, 0]


def _pixel_grid(H, W, device):
    i = torch.arange(H, device=device, dtype=torch.float32).view(-1, 1)
    j = torch.arange(W, device=device, dtype=torch.float32).view(1, -1)
    return i, j


def clean_image(img, moon, clip_level=None):
    """Keep only the fine structure of the corona. Returns (cleaned, mask, clip_level).

    `mask` is 1 where `cleaned` is valid: outside the moon, up to the largest full circle that
    fits in the image. Lights that are compared must share the `clip_level`: pass None for the
    first one, and what it returned for the others."""
    H, W = img.shape
    center_i, center_j, r_min = moon
    r_max = min(center_i, H - center_i, center_j, W - center_j)
    assert MIN_MARGIN_PX < r_min < r_max - MIN_MARGIN_PX, "bad moon, or too close to the border"

    # Unwrap the corona: a row is a circle around the moon, the first one is the largest.
    n_r = int(r_max - r_min + 1)
    n_theta = int(2 * math.pi * r_max)
    row, col = _pixel_grid(n_r, n_theta, img.device)
    r = r_max - row * (r_max - r_min) / (n_r - 1)
    theta = 2 * math.pi * col / (n_theta - 1)
    polar = _sample(img, center_i + r * torch.sin(theta), center_j + r * torch.cos(theta))

    if clip_level is None:
        brightest = polar[polar.sum(dim=1).argmax()]
        clip_level = brightest[brightest > 0].quantile(CLIP_QUANTILE)
    polar = polar.clamp(max=clip_level)

    # Remove what changes slowly around the moon.
    spectrum = torch.fft.rfft(polar, dim=1)
    spectrum[:, :N_LOW_FREQUENCIES] = 0.0
    polar = torch.fft.irfft(spectrum, n=n_theta, dim=1)

    # Wrap it back.
    i, j = _pixel_grid(H, W, img.device)
    r = torch.sqrt((i - center_i) ** 2 + (j - center_j) ** 2)
    theta = torch.atan2(i - center_i, j - center_j)
    theta = torch.where(theta < 0, theta + 2 * math.pi, theta)
    row = (r_max - r) * (n_r - 1) / (r_max - r_min)
    col = theta / (2 * math.pi) * (n_theta - 1)
    mask = ((r > r_min) & (r <= r_max)).float()
    return _sample(polar, row, col) * mask, mask, clip_level


def warp(img, transform):
    """Apply a transform to an image."""
    H, W = img.shape
    shift_i, shift_j, angle_deg = transform
    angle = torch.tensor(math.radians(angle_deg), device=img.device, dtype=torch.float32)
    cos, sin = torch.cos(angle), torch.sin(angle)
    # Go backwards: where in `img` does each pixel of the result come from?
    i, j = _pixel_grid(H, W, img.device)
    di = i - H / 2 - shift_i
    dj = j - W / 2 - shift_j
    return _sample(img, di * cos - dj * sin + H / 2, di * sin + dj * cos + W / 2)


def _blur(img, sigma):
    if sigma == 0:
        return img
    return gaussian_blur(img[None, None], kernel_size=min(MAX_BLUR_KERNEL_PX, 4 * sigma + 1),
                         sigma=float(sigma))[0, 0]


def _max_shift(ii_a, ii_b):
    """How far the first round of `align_pair` searches, in pixels.

    Generous on purpose: the corona usually moves much less."""
    radius = (ii_a.moon[2] + ii_b.moon[2]) / 2.0
    drift = abs(ii_b.timestamp - ii_a.timestamp) * (MOON_DRIFT_PER_SEC * radius)
    return 2.0 * (5.0 * (ii_a.moon_std_px + ii_b.moon_std_px) + drift + 3.0)


def _difference(img_a, img_b, mask):
    return ((torch.abs(img_a - img_b) * mask).sum() / (mask.sum() + 1e-9)).item()


def align_pair(target, target_mask, source, source_mask, max_shift):
    """The transform that puts `source` onto `target`; both come from `clean_image`.

    The first round tries shifts up to `max_shift` pixels."""
    px_per_degree = max(target.shape) * (math.pi / 180.0)      # more than any pixel moves
    shift_step = max_shift / GRID[-1]
    angle_step_deg = FIRST_ANGLE_STEP_DEG
    best, best_img, best_mask = (0.0, 0.0, 0.0), None, None
    while True:
        angle_step_px = angle_step_deg * px_per_degree
        search_shift = shift_step >= MIN_STEP_PX
        search_angle = angle_step_px >= MIN_STEP_PX
        if not (search_shift or search_angle):
            return best

        step_px = max(angle_step_px, shift_step)
        sigma = 0 if step_px < SHARP_STEP_PX else math.ceil(min(MAX_BLUR_SIGMA, step_px))
        blurred_target = _blur(target, sigma)

        shifts_i = [best[0] + shift_step * k for k in GRID] if search_shift else [best[0]]
        shifts_j = [best[1] + shift_step * k for k in GRID] if search_shift else [best[1]]
        angles_deg = [best[2] + angle_step_deg * k for k in GRID] if search_angle else [best[2]]
        for candidate in itertools.product(shifts_i, shifts_j, angles_deg):
            img = _blur(warp(source, candidate), sigma)
            mask = warp(source_mask, candidate)
            if best_img is not None:
                # Compare both on the same pixels. `best_img` keeps the blur of the round
                # that found it.
                common = target_mask * best_mask * mask
                if (_difference(blurred_target, best_img, common)
                        < _difference(blurred_target, img, common)):
                    continue
            best, best_img, best_mask = candidate, img, mask

        # Halve the steps, but not where the best is at the edge of the grid: the true one may be
        # outside, so the next round searches around it with the same step.
        shift_at_edge = (best[0] in (shifts_i[0], shifts_i[-1])
                         or best[1] in (shifts_j[0], shifts_j[-1]))
        angle_at_edge = best[2] in (angles_deg[0], angles_deg[-1])
        if search_shift and not shift_at_edge:
            shift_step /= 2.0
        if search_angle and not angle_at_edge:
            angle_step_deg /= 2.0
