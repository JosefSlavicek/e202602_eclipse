"""Reduce the large brightness differences around each ring, and keep the fine structures.

On the same ring, bright streamers and dark holes differ so much that a gray image cannot show the
fine structures in both. So where the brightness changes a lot along the ring, over a wide area,
the change is made smaller:
  1. Blur the image strongly, so that only the wide structures are left.
  2. Calculate how steeply they rise and fall along each ring, and how much of that to remove.
  3. Add up what is removed along the ring, and subtract that from the image.
What is subtracted is as smooth as the blurred image, so the fine structures are not touched.

Tensors are on the GPU. Polar images have one row per radius and one column per angle.
"""

import torch
import torch.nn.functional as F

# Sigma of the blur: along the ring in degrees, and across the rings as a fraction of the mean
# radius of all rings, so it is the same number of pixels everywhere.
BLUR_DEGREES = 4.0
BLUR_RADIUS_FRACTION = 0.03
# Slopes much smaller than this are kept, steeper ones are reduced. In ln(brightness) per degree.
STEEP = 0.015
# Very steep slopes become proportional to slope ** POWER: 1 would keep them, 0 would make them all
# equally steep.
POWER = 0.3
# The reduction fades out between these distances, in moon radii.
FADE_RADII = (3.0, 3.5)
# Distance between the rows of the polar image, and between the samples of its outermost row.
STEP_PX = 0.5
# Sigma of the blur of the rings' mean corrections, across the rings.
MEAN_BLUR_PX = 10.0


def _blur_angle(polar, sigma):
    """Blur along the rings, which are closed circles.

    polar:    (n_radii, n_angles) float32 tensor
    sigma:    float, in columns
    returns:  (n_radii, n_angles) float32 tensor
    """
    n = polar.shape[1]
    x = torch.arange(n, device=polar.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (torch.minimum(x, n - x) / sigma) ** 2)
    kernel = kernel / kernel.sum()
    # A blur that wide is much faster with FFTs.
    return torch.fft.irfft(torch.fft.rfft(polar, dim=1) * torch.fft.rfft(kernel), n=n, dim=1)


def _blur_radius(polar, sigma):
    """Blur across the rings.

    polar:    (n_radii, n_angles) float32 tensor
    sigma:    float, in rows
    returns:  (n_radii, n_angles) float32 tensor
    """
    n = int(3 * sigma) + 1
    x = torch.arange(-n, n + 1, device=polar.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    padded = F.pad(polar.t()[:, None], (n, n), mode="replicate")
    return F.conv1d(padded, kernel.view(1, 1, -1))[:, 0].t()


def reduce_contrast(evened, no_data, rings):
    """Reduce the large differences around each ring.

    evened:   (H, W) float32 tensor, ln(brightness) relative to the ring, without holes
    no_data:  (H, W) bool tensor, True where the merged image is unknown
    rings:    Rings
    returns:  (H, W) float32 tensor, like `evened`
    """
    # Start a bit closer to the center than all pixels with data, so that all are corrected.
    r_from = min(rings.radius, float(rings.distance[~no_data].min())) - 3.0
    r_to = FADE_RADII[1] * rings.radius
    polar, r = rings.to_polar(evened, r_from, r_to, STEP_PX)
    column_degrees = 360 / polar.shape[1]
    wide = _blur_angle(polar, BLUR_DEGREES / column_degrees)
    wide = _blur_radius(wide, BLUR_RADIUS_FRACTION * float(r.mean()) / STEP_PX)

    # The slope at each column, in ln(brightness) per degree, and which fraction of it to remove:
    # nearly 0 where it is flat, more where it is steep.
    slope = (torch.roll(wide, -1, 1) - torch.roll(wide, 1, 1)) / (2 * column_degrees)
    keep = (1 + (slope / STEEP) ** 2) ** (-(1 - POWER) / 2)
    fade = (r / rings.radius - FADE_RADII[0]) / (FADE_RADII[1] - FADE_RADII[0])
    fade = fade.clamp(0, 1).view(-1, 1)
    remove_fraction = (1 - keep) * (1 - fade)

    # What to remove from the step to the next column, with the mean fraction of both columns.
    step = torch.roll(wide, -1, 1) - wide
    removed_step = (remove_fraction + torch.roll(remove_fraction, -1, 1)) / 2 * step
    # Around the full circle this must add up to 0, or the ring would not close. So scale down what
    # is removed from the rising or from the falling parts, whichever total is larger.
    rising_total = removed_step.clamp(min=0).sum(dim=1, keepdim=True)
    falling_total = (-removed_step).clamp(min=0).sum(dim=1, keepdim=True)
    smaller = torch.minimum(rising_total, falling_total)
    removed_step = removed_step * torch.where(
        removed_step > 0,
        smaller / rising_total.clamp(min=1e-12), smaller / falling_total.clamp(min=1e-12))

    # Add up the steps, starting with 0 at the first column. Minus, because they are removed.
    correction = -torch.roll(torch.cumsum(removed_step, dim=1), 1, 1)
    correction[:, 0] = 0
    # The first column is arbitrary, so shift each ring to a mean of about 0. Only about, because
    # the mean is blurred across the rings.
    mean = correction.mean(dim=1, keepdim=True)
    correction = correction - _blur_radius(mean, MEAN_BLUR_PX / STEP_PX)

    inside = (rings.distance >= r_from) & (rings.distance <= r_to)
    return evened + torch.where(inside, rings.from_polar(correction, r), 0.0)
