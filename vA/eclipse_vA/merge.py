"""Merge all lights into one image of the corona: its brightness per second.

Each light is first divided by its exposure time, by its gain, and next to the moon by the
fraction of the brightness that is kept there (see moon_edge.py).

Then each pixel is the weighted average of all lights that see it:
  - The weight map of a light favors pixels that are neither too dark nor too bright. So the
    bright inner corona comes from short exposures, and the faint outer corona from long ones.
  - It is multiplied by the exposure time, because longer exposures are less noisy.
  - Next to the moon the weight goes down to 0. The moon hides a different part of the corona in
    each light, and a sudden end would leave a visible line in the merged image.
"""

import numpy as np
import torch
import tqdm

from eclipse_vA.flatcal import cuda_device
from eclipse_vA.lightprep import load_light
from eclipse_vA.moon_edge import DIMMING_STEP_PX
from eclipse_vA.squares import distance_from, move

# The weight of a light is 0 up to this distance from the moon's edge ...
FADE_START_PX = 3.0
# ... and complete from this one on.
FADE_END_PX = 9.0
# Cut off at each side of the merged image. More than any shift, so all lights cover the rest.
BORDER_PX = 33
# Value of pixels without data: in every light they are on the moon, too close to it, or
# saturated.
NO_DATA = -1.0


def _interpolate(values, x):
    """`values` at the fractional index `x`, constant beyond both ends."""
    x = x.clamp(0, len(values) - 1.001)     # just below the last index, so that n + 1 exists
    n = x.floor().long()
    return values[n] + (x - n) * (values[n + 1] - values[n])


def fade_and_scale(ii, edge_brightness_profile, shape, device):
    """What the moon's edge and the gain do to one light, after it was moved by its shift.

    edge_brightness_profile:  (n,) float64 array, see moon_edge.measure_dimming
    shape:                    (H, W) of the light
    returns:
      fade   (H, W) float32 tensor, 0 .. 1, multiply the weight by this
      scale  (H, W) float32 tensor, divide the brightness by this: it is the gain, times the
             fraction of the brightness that is kept next to the moon
    """
    distance = distance_from(np.add(ii.moon[:2], ii.shift), shape, device) - ii.moon[2]
    u = ((distance - FADE_START_PX) / (FADE_END_PX - FADE_START_PX)).clamp(0, 1)
    fade = u * u * (3 - 2 * u)      # an S-curve from 0 to 1
    profile = torch.from_numpy(edge_brightness_profile).float().to(device)
    return fade, ii.gain * _interpolate(profile, distance / DIMMING_STEP_PX)


def merge_lights(image_infos, lights_dir, edge_brightness_profile):
    """The merged image.

    `edge_brightness_profile` comes from moon_edge.measure_dimming: the fraction of the brightness
    that is kept at each distance from the moon's edge, 1 means no dimming."""
    device = cuda_device()
    largest_shift = np.abs([ii.shift for ii in image_infos]).max()
    if largest_shift > BORDER_PX:
        raise RuntimeError(f"a light is shifted by {largest_shift:.1f} px, more than BORDER_PX")

    total = total_weight = 0.0
    for ii in tqdm.tqdm(image_infos, desc="merge lights"):
        brightness, overburn, weight = (
            torch.from_numpy(load_light(lights_dir, ii, name)).to(device)
            for name in ("corrected", "overburn", "weight"))
        brightness = brightness / ii.exposure_time
        weight = weight * ~overburn

        fade, scale = fade_and_scale(ii, edge_brightness_profile, weight.shape, device)
        # Weighted before it is moved: moving interpolates, and must not mix in saturated pixels.
        factor = fade * ii.exposure_time
        total = total + (factor * move(weight * brightness, ii.shift) / scale).double()
        total_weight = total_weight + (factor * move(weight, ii.shift)).double()

    merged = torch.where(total_weight > 0, total / total_weight, NO_DATA).float()
    merged = merged[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX].cpu().numpy()
    print(f"merged {len(image_infos)} lights, {(merged == NO_DATA).sum()} pixels have no data")
    return merged
