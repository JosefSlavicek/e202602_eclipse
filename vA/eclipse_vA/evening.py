"""Even out the brightness of the corona, so that its structures are visible everywhere.

The corona is many times brighter close to the moon than further out, no screen can show that at
once.
  1. Subtract most of the glow of the sky.
  2. Take out the prominences: they are much brighter than the corona and would spoil the next
     step. The corona is continued behind them, and also into the moon.
  3. Divide each thin ring around the moon by its mean brightness.

From step 2 on everything is in ln(brightness). So the division is a subtraction, and the mean is
the mean of the logarithms.

Images are (H, W), and tensors are on the GPU.
"""

import numpy as np
import torch
import torch.nn.functional as F

from eclipse_vA.fill import fill_moon, fill_patches
from eclipse_vA.flatcal import cuda_device
from eclipse_vA.merge import BORDER_PX, NO_DATA
from eclipse_vA.prominences import MAX_PROMINENCE_DISTANCE_PX, find_prominences
from eclipse_vA.rings import Rings, smooth_profile

# The area without data may reach this far beyond the moon's edge, not more.
MAX_BEYOND_EDGE_PX = 16.0

# The glow is as bright as the darkest pixels of a ring: this quantile, smoothed by this much in
# ln(r).
GLOW_QUANTILE = 0.005
GLOW_SIGMA = 0.06
# Close to the moon even the darkest pixels are corona. So nothing is subtracted up to the first of
# these distances, in moon radii, and this fraction of the glow from the second one on.
GLOW_FROM_RADII = 1.2
GLOW_TO_RADII = 4.0
GLOW_FRACTION = 0.9
# The glow is not the same in all directions. That is measured in wide rings between these
# distances, in moon radii, each divided into sectors: the glow is this quantile of a sector,
# compared with the other sectors of the ring. The median of the rings is used.
DIRECTION_RADII = (3.0, 6.0)
DIRECTION_RINGS = 6
DIRECTION_SECTORS = 36
DIRECTION_QUANTILE = 0.02
# The subtraction can leave 0 or less, which has no logarithm. So below about this fraction of the
# median of their ring, pixels approach 0 more and more slowly.
FLOOR = 0.02

# The corona is continued into the moon from this far outside of it, a bit more than MARGIN_PX of
# rings.py, where the rings start.
FILL_MARGIN_PX = 2.5
# Smoothing of the signal fraction in ln(r).
SIGNAL_SIGMA = 0.04


def _moon_disk(merged, image_infos):
    """The disk around the average moon that covers all pixels without data.

    merged:       (H, W) float32 array, brightness, NO_DATA where unknown
    image_infos:  list of ImageInfo, the merged lights
    returns:      center (i, j) and radius, floats in pixels
    """
    center = np.mean([np.add(ii.moon[:2], ii.shift) for ii in image_infos], axis=0) - BORDER_PX
    i, j = np.nonzero(merged == NO_DATA)
    # A tiny bit more, so that rounding does not leave out the furthest pixel.
    radius = float(np.hypot(i - center[0], j - center[1]).max()) + 1e-3
    if radius > image_infos[0].moon[2] + MAX_BEYOND_EDGE_PX:
        raise RuntimeError(f"pixels up to {radius:.0f} px from the moon's center have no data")
    return (float(center[0]), float(center[1])), radius


def _glow_directions(img, rings):
    """How bright the glow is in each direction.

    img:      (H, W) float32 tensor, brightness
    rings:    Rings
    returns:  (H, W) float32 tensor, 1 is the average; depends only on the direction
    """
    edges = np.geomspace(*DIRECTION_RADII, DIRECTION_RINGS + 1) * rings.radius
    sector = (rings.angle + np.pi) / (2 * np.pi) * DIRECTION_SECTORS
    sector = sector.long().clamp(max=DIRECTION_SECTORS - 1)
    logs = []
    for r_from, r_to in zip(edges, edges[1:]):
        ring = (rings.distance >= r_from) & (rings.distance < r_to)
        values, sectors = img[ring], sector[ring]
        dark = np.log([float(torch.quantile(values[sectors == n], DIRECTION_QUANTILE))
                       for n in range(DIRECTION_SECTORS)])
        logs.append(dark - np.median(dark))
    glow = np.median(logs, axis=0)

    # Smooth it: keep only waves with one or two periods around the circle. Finer ones would be
    # corona.
    # cos and sin are passed in, because this is used with numpy and with torch.
    def waves(angle, cos, sin):
        return [cos(angle), sin(angle), cos(2 * angle), sin(2 * angle)]

    angles = -np.pi + (np.arange(DIRECTION_SECTORS) + 0.5) * 2 * np.pi / DIRECTION_SECTORS
    columns = np.stack([np.ones_like(angles), *waves(angles, np.cos, np.sin)], axis=1)
    factors = np.linalg.lstsq(columns, glow, rcond=None)[0][1:]     # without the constant
    return torch.exp(sum(factor * wave for factor, wave in
                         zip(factors, waves(rings.angle, torch.cos, torch.sin))))


def _subtract_glow(img, rings, log_median):
    """Step 1: ln(img - most of the glow).

    img:         (H, W) float32 tensor, brightness
    rings:       Rings
    log_median:  profile (see rings.py), median of ln(brightness)
    returns:     (H, W) float32 tensor, ln(brightness)
    """
    directions = _glow_directions(img, rings)
    r, dark = rings.quantile(img / directions, GLOW_QUANTILE)
    log_glow = rings.extended(smooth_profile(r, np.log(dark), GLOW_SIGMA))

    def log_amount(rr):         # what to subtract
        # From 0 to 1 between the two distances, as an S-curve over ln(r).
        t = np.log(np.maximum(rr, 1.0) / (GLOW_FROM_RADII * rings.radius))
        t = np.clip(t / np.log(GLOW_TO_RADII / GLOW_FROM_RADII), 0, 1)
        fraction = GLOW_FRACTION * t * t * (3 - 2 * t)
        return log_glow(rr) + np.log(np.maximum(fraction, 1e-12))

    corona = img - torch.exp(rings.to_image(log_amount)) * directions
    floor = FLOOR * torch.exp(rings.to_image(log_median))
    # softplus is here just to avoid small (even negative) log inputs
    return torch.log(floor * F.softplus(corona / floor).clamp(min=1e-3))


def _fill_corona(log_img, prominences, rings):
    """Step 2: continue the corona behind the prominences and into the moon.

    log_img:      (H, W) float32 tensor, ln(brightness)
    prominences:  (H, W) bool array, True on prominences
    rings:        Rings
    returns:      (H, W) float32 tensor, `log_img` with these areas filled
    """
    half = int(rings.radius + MAX_PROMINENCE_DISTANCE_PX) + 12     # and some corona around
    corner = np.array(rings.center).astype(int) - half
    box = np.s_[corner[0]:corner[0] + 2 * half, corner[1]:corner[1] + 2 * half]
    moon = (rings.distance[box] <= rings.radius + FILL_MARGIN_PX).cpu().numpy()
    patches = prominences[box]

    part = log_img[box].cpu().numpy().astype(np.float64)
    part = fill_patches(part, patches & ~moon, ~patches & ~moon).astype(np.float32)
    part = fill_moon(part, moon, rings.center - corner)
    filled = log_img.clone()
    filled[box] = torch.from_numpy(part).to(log_img.device)
    return filled


def _signal_fraction(log_median, log_corona, rings):
    """How much of the brightness is left without the glow.

    log_median:  profile (see rings.py), median of ln(brightness) with the glow
    log_corona:  (H, W) float32 tensor, ln(brightness) without the glow
    rings:       Rings
    returns:     (H, W) float32 tensor, 0 .. 1; depends only on the distance from the moon
    """
    # Both medians are smooth, because any wiggle in this would become a visible ring.
    log_corona_median = rings.median_profile(log_corona)
    r = np.arange(rings.radius + 2, float(rings.distance.max()) + 2, 0.5)
    log_fraction = np.minimum(log_corona_median(r) - log_median(r), 0.0)
    return torch.exp(rings.to_image(smooth_profile(r, log_fraction, SIGNAL_SIGMA))).clamp(max=1.0)


def even_out(merged, image_infos):
    """All three steps.

    merged:       (H, W) float32 array, brightness, NO_DATA where unknown
    image_infos:  list of ImageInfo, the merged lights
    returns:
      evened_corona    (H, W) float32 tensor, ln(brightness) minus its mean on the ring, -6 .. 6,
                       filled behind the prominences and in the moon
      evened_all       the same with prominences, not filled; meaningless where there is no data
      prominences      (H, W) bool array, True on prominences
      signal_fraction  (H, W) float32 tensor, see _signal_fraction
    """
    rings = Rings(merged.shape, *_moon_disk(merged, image_infos), cuda_device())
    img = torch.from_numpy(merged).to(rings.distance.device)
    no_data = img == NO_DATA
    img = torch.where(no_data, 0.0, img)
    log_median = rings.median_profile(torch.log(img.clamp(min=1e-12)))

    log_all = _subtract_glow(img, rings, log_median)
    prominences = find_prominences(log_all, no_data, rings)
    log_corona = _fill_corona(log_all, prominences, rings)

    ring_mean = rings.to_image(rings.mean_profile(log_corona))
    evened_corona = (log_corona - ring_mean).clamp(-6, 6)
    evened_all = (log_all - ring_mean).clamp(-6, 6)
    return evened_corona, evened_all, prominences, _signal_fraction(log_median, log_corona, rings)
