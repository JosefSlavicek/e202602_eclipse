"""Measure how bright each light is compared with the others: its gain.

Divided by their exposure times, all lights should show the same brightness. They do not: the
camera rounds the exposure times it reports, the shutter is sometimes off, and the sky lets
through more or less light. Without a correction, the merged image would have steps where the
usable part of a light ends.

One number per light is enough, because each of these makes the whole light brighter or darker
by the same factor, and the sensor is linear: twice the light gives twice the value.

One thing is not corrected: near the start and end of totality the sky itself is brighter. That
adds light instead of multiplying it, which shows mostly far from the sun.

  1. Merge all lights into one image, each divided by its gain. The gains start at 1.
  2. The new gain of a light is how much brighter it is than that image.
  3. Repeat until the gains stop changing. It takes several rounds, because each light is itself
     a part of the merged image.
"""

import numpy as np
import torch
import tqdm

from eclipse_vA.flatcal import cuda_device
from eclipse_vA.squares import load_squares, merge_squares

# Pixels on the moon, or this close to its edge, are not measured: the dark moon blurs into them.
# This is stricter than in squares.merge_squares, which needs the corona close to the moon.
MOON_MARGIN_PX = 12.0
# A light is measured where it should be between these values (white is 1): darker pixels are too
# noisy, brighter ones may be close to saturation.
MIN_SIGNAL = 0.003
MAX_SIGNAL = 0.5
# A light with fewer such pixels cannot be measured.
MIN_PIXELS = 500
# The gains are final when none changes by more than this fraction in a round.
MAX_CHANGE = 5e-4
MAX_ROUNDS = 20


def _weighted_median(values, weights):
    values, order = values.sort()
    sums = torch.cumsum(weights[order].double(), dim=0)
    return float(values[torch.searchsorted(sums, sums[-1] / 2)])


def _measure_gain(light, shift, merged, known, device):
    """Brightness of the light divided by that of the merged image, NaN if it cannot be measured."""
    brightness, usable, _, distance = light.moved(shift, device)
    signal = merged * light.exposure_time       # what the light should have got
    good = (usable & known & (distance > MOON_MARGIN_PX)
            & (signal > MIN_SIGNAL) & (signal < MAX_SIGNAL))
    if int(good.sum()) < MIN_PIXELS:
        return np.nan
    # Brighter pixels have less relative noise.
    return _weighted_median((brightness / merged)[good], signal[good])


def measure_gains(exposure_groups, lights_dir):
    """Set `gain` on every ImageInfo."""
    device = cuda_device()
    image_infos = [ii for t in sorted(exposure_groups) for ii in exposure_groups[t]]
    lights = load_squares(image_infos, lights_dir)
    shifts = [ii.shift for ii in image_infos]

    gains = np.ones(len(lights))
    for n in range(1, MAX_ROUNDS + 1):
        merged, known = merge_squares(lights, shifts, gains, device)
        new_gains = np.array([
            _measure_gain(light, shift, merged, known, device)
            for light, shift in zip(tqdm.tqdm(lights, desc=f"gains, round {n}"), shifts)])
        # Only gains relative to each other matter: keep their mean at 1.
        new_gains /= np.nanmean(new_gains)
        change = np.nanmax(np.abs(new_gains / gains - 1))
        gains = new_gains
        print(f"gains: round {n}, largest change {100 * change:.2f}%")
        if change < MAX_CHANGE:
            break
    else:
        raise RuntimeError(f"the gains still change after {MAX_ROUNDS} rounds")

    for ii, gain in zip(image_infos, gains):
        ii.gain = float(gain)
        if np.isnan(gain):
            print(f"gains: cannot measure {ii.path.name} ({ii.exposure_time:.6f} s), too few good "
                  "pixels")
    print(f"gains: {np.nanmin(gains):.3f} .. {np.nanmax(gains):.3f}")
