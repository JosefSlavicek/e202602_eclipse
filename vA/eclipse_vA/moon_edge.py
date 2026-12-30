"""Measure the moon's edge exactly, so that the corona right next to it can be merged.

During totality the moon moves over the corona, so close to its edge a pixel is hidden in some
lights and visible in others. To use it from the lights that do see it, two things are needed:

  1. Where the moon is. moon.py is about 1 px off. Here a circle is fitted to the edge in every
     light that shows it well. The centers of these circles must lie on a straight path, at
     constant speed, so a line is fitted to them. All lights get the median radius.
  2. How much darker the corona gets there. The image is slightly blurred, which mixes the dark
     moon into the first few pixels next to it. This is the same in all lights, so it is
     measured once and can be divided out.

Positions are (i, j) = (row, column).
"""

import numpy as np
import tqdm
from scipy.ndimage import map_coordinates

from eclipse_vA.flatcal import cuda_device
from eclipse_vA.lightprep import load_light
from eclipse_vA.squares import load_squares, merge_squares

# The edge is searched along this many rays from the center, from this far inside of the edge
# found by moon.py to this far outside, in steps of this size.
N_RAYS = 1440
INSIDE_PX = 12
OUTSIDE_PX = 18
STEP_PX = 0.25
# How dark the moon is: the median of this many samples at the inner end of a ray.
N_MOON_SAMPLES = 16
# How bright the corona is: the median of the samples this far outside of the edge.
CORONA_FROM_PX = 5
CORONA_TO_PX = 9
# The corona must be brighter than the moon by at least this (white is 1).
MIN_CONTRAST = 1e-4
# A circle needs at least this many good rays.
MIN_RAYS = 300
# A circle further than this from the moon of moon.py, in position or radius, is wrong.
MAX_CORRECTION_PX = 8
# The path of the moon needs at least this many circles.
MIN_CIRCLES = 10

# The dimming is measured at these distances from the edge. Further out, nothing is dimmed.
DIMMING_STEP_PX = 0.5
DIMMING_DISTANCES_PX = np.arange(0.0, 12.01, DIMMING_STEP_PX)
# To measure it, each light is compared with a merged image. That image only uses pixels further
# than this from the moon's edge, where nearly nothing is dimmed. So close to the edge of one
# light, it comes from other lights, in which the moon is elsewhere.
CLEAR_PX = 8.0
# Pixels with less weight than this are almost black or almost saturated. No weight is below
# WEIGHT_FLOOR of lightprep.py, which is 1e-4.
MIN_WEIGHT = 1.5e-4


def _is_close(misfit, used, limit):
    """Where the misfit is below `limit` times the typical one of the points `used` in the fit."""
    # For normally distributed errors, 1.48 * median is the standard deviation.
    return np.abs(misfit) < limit * 1.48 * np.median(np.abs(misfit[used]))


def _fit_edge(img, usable, moon):
    """(i, j, radius) of the circle where the brightness is halfway between moon and corona.

    Starts from `moon`. Returns None if the edge is not seen well enough."""
    angles = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    rays = np.arange(N_RAYS)
    distances = np.arange(moon[2] - INSIDE_PX, moon[2] + OUTSIDE_PX, STEP_PX)
    # If the center is off by (di, dj), the edge is found at radius + di * sin + dj * cos.
    effects = np.stack([np.sin(angles), np.cos(angles), np.ones(N_RAYS)], axis=1)

    center, radius = np.array(moon[:2]), moon[2]
    # Repeat, each time with rays from the better center.
    for _ in range(6):
        points = [center[0] + distances[:, None] * np.sin(angles),
                  center[1] + distances[:, None] * np.cos(angles)]
        samples = map_coordinates(img, points, order=1, output=np.float64)    # (distance, ray)
        samples_usable = map_coordinates(usable, points, order=1, output=np.float64)

        from_edge = distances - radius       # negative on the moon
        dark = np.median(samples[:N_MOON_SAMPLES], axis=0)
        bright = np.median(
            samples[(from_edge > CORONA_FROM_PX) & (from_edge < CORONA_TO_PX)], axis=0)
        halfway = (dark + bright) / 2
        # The first sample brighter than that, 0 if there is none. It cannot be the edge if it is
        # right at the start of the ray.
        first = np.argmax(samples > halfway, axis=0)
        good = ((first > 2) & (bright > dark + MIN_CONTRAST)
                & (samples_usable[from_edge < CORONA_TO_PX].min(axis=0) > 0.999))
        if good.sum() < MIN_RAYS:
            return None

        # The edge is between samples first - 1 and first. On bad rays this is nonsense, but they
        # are not used.
        below, above = samples[first - 1, rays], samples[first, rays]
        part = (halfway - below) / np.where(above > below, above - below, 1)
        edge = distances[first - 1] + STEP_PX * np.clip(part, 0, 1)

        # Fit the circle, then again without the rays that fit badly.
        used = good
        for _ in range(4):
            fit = np.linalg.lstsq(effects[used], edge[used], rcond=None)[0]
            used = good & _is_close(edge - effects @ fit, used, 3)
        center, radius = center + fit[:2], fit[2]
        if max(abs(radius - moon[2]), np.hypot(*(center - moon[:2]))) > MAX_CORRECTION_PX:
            return None
    return center[0], center[1], radius


def _fit_line(x, y):
    """Straight line through the points, ignoring outliers: (its coefficients, std around it)."""
    used = np.ones(len(x), dtype=bool)
    for _ in range(4):
        line = np.polyfit(x[used], y[used], 1)
        misfit = y - np.polyval(line, x)
        used = _is_close(misfit, used, 3.5)
    return line, misfit[used].std()


def refine_moons(image_infos, lights_dir):
    """Replace `moon` on every ImageInfo by its exact position. All get the same radius."""
    seconds, circles = [], []
    t0 = min(ii.timestamp for ii in image_infos)
    for ii in tqdm.tqdm(image_infos, desc="fit the moon's edge"):
        usable = (~load_light(lights_dir, ii, "overburn")).astype(np.float32)
        circle = _fit_edge(load_light(lights_dir, ii, "corrected"), usable, ii.moon)
        if circle is not None:
            seconds.append(ii.timestamp - t0)
            # Moved by its shift, because the path is only straight on the aligned corona.
            circles.append((circle[0] + ii.shift[0], circle[1] + ii.shift[1], circle[2]))
    if len(circles) < MIN_CIRCLES:
        raise RuntimeError(f"only {len(circles)} lights show the moon's edge well")

    seconds, circles = np.array(seconds), np.array(circles)
    line_i, std_i = _fit_line(seconds, circles[:, 0])
    line_j, std_j = _fit_line(seconds, circles[:, 1])
    radius = float(np.median(circles[:, 2]))
    for ii in image_infos:
        t = ii.timestamp - t0
        ii.moon = (float(np.polyval(line_i, t)) - ii.shift[0],
                   float(np.polyval(line_j, t)) - ii.shift[1], radius)
    print(f"moon edge: seen well in {len(circles)} of {len(image_infos)} lights, radius "
          f"{radius:.2f} px, centers ({std_i:.2f}, {std_j:.2f}) px (std) off a straight path")


def measure_dimming(image_infos, lights_dir):
    """Fraction of the corona's brightness that is kept at each of DIMMING_DISTANCES_PX.

    1 means no dimming."""
    device = cuda_device()
    lights = load_squares(image_infos, lights_dir)
    shifts = [ii.shift for ii in image_infos]
    gains = [ii.gain for ii in image_infos]
    merged, known = merge_squares(lights, shifts, gains, device, moon_margin=CLEAR_PX)

    parts = [[] for _ in DIMMING_DISTANCES_PX]
    for light, shift, gain in zip(tqdm.tqdm(lights, desc="measure dimming"), shifts, gains):
        brightness, usable, weight, distance = light.moved(shift, device)
        # The index of the closest of DIMMING_DISTANCES_PX.
        index = (distance / DIMMING_STEP_PX).round()
        good = usable & known & (weight > MIN_WEIGHT)
        for n, part in enumerate(parts):
            here = good & (index == n)
            part.append((brightness[here] / gain / merged[here]).cpu().numpy())
    profile = np.array([np.median(np.concatenate(part)) for part in parts])
    if not np.isfinite(profile).all():
        raise RuntimeError(f"cannot measure the dimming at the moon's edge: {profile}")

    # Far from the edge nothing is lost, and the closer to it, the less is kept.
    profile = np.minimum(np.maximum.accumulate(profile / np.median(profile[-6:])), 1.0)
    print("moon edge: brightness kept at 1/2/3/4/6 px: "
          + "/".join(f"{x:.2f}" for x in np.interp([1, 2, 3, 4, 6], DIMMING_DISTANCES_PX, profile)))
    return profile
