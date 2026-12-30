"""Turn the merged image into a gray image, 0 (black) .. 1 (white), that shows the whole corona.

  1. Even out the brightness (evening.py).
  2. Reduce the large differences around each ring (contrast.py).
  3. Turn ln(brightness) into gray values, slowly fading to black further out.
  4. Step 2 also brightens the dark areas around 1.3 - 2.5 moon radii. Darken them again.

The corona and the prominences are kept apart, because they are sharpened differently later.

Images are (H, W), and tensors are on the GPU.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from eclipse_vA.contrast import reduce_contrast
from eclipse_vA.evening import FILL_MARGIN_PX, even_out, fill_corona, moon_rings
from eclipse_vA.merge import NO_DATA
from eclipse_vA.prominences import GROW_PX
from eclipse_vA.rings import smooth_profile

# These values become nearly black and nearly white, in ln(brightness) relative to the ring. Far
# out, where nearly everything was glow, black is higher: only what is brighter than its ring is
# visible.
BLACK = -0.8
BLACK_FAR_OUT = 0.1
WHITE = 0.8
# Close to black and white, gray values approach them smoothly, over about this range.
SOFTNESS = 0.08

# How much brighter than the corona, in ln, prominences are shown: unchanged up to KNEE. Above it
# compressed, and never more than KNEE + RANGE.
PROMINENCE_KNEE = 0.20
PROMINENCE_RANGE = 0.40

# Step 4. How dark a ring gets is this quantile of it, for rings of this width.
DARK_QUANTILE = 0.01
DARK_RING_PX = 2.0
# It is smoothed by this in ln(r), and used from this far outside of the moon to this many radii.
DARK_SIGMA = 0.02
DARK_FROM_PX = 3
DARK_TO_RADII = 4.5
# How gradually the darkening sets in below the median: larger spares pixels near the median more.
DARK_KNEE = 0.3


def _to_gray(log_img, signal_fraction):
    """Step 3: gray values.

    log_img:          (H, W) float32 tensor, ln(brightness) relative to the ring
    signal_fraction:  (H, W) float32 tensor, 0 .. 1, see evening.py
    returns:          (H, W) float32 tensor, 0 .. 1
    """
    # Gray is linear in brightness between black and white, hence the exp.
    black = torch.exp(BLACK * signal_fraction + BLACK_FAR_OUT * (1 - signal_fraction))
    gray = (torch.exp(log_img) - black) / (math.exp(WHITE) - black)
    # Like clamp(0, 1), but without sharp bends.
    gray = SOFTNESS * (F.softplus(gray / SOFTNESS) - F.softplus((gray - 1) / SOFTNESS))
    # Fade to black where little was left after subtracting the glow.
    return gray.clamp(0, 1) * torch.sqrt(signal_fraction)


def _prominence_excess(log_all, log_corona, prominences, no_data, rings):
    """How much brighter the image is than the filled corona, limited.

    0 except on prominences and right at the moon.

    log_all:      (H, W) float32 tensor, ln(brightness) relative to the ring
    log_corona:   the same, with the corona continued behind the prominences and into the moon
    prominences:  (H, W) bool array, True on prominences
    no_data:      (H, W) bool tensor, True where the merged image is unknown
    rings:        Rings
    returns:      (H, W) float32 tensor, difference in ln
    """
    # 1 in the prominences, going down to 0 at their edge.
    inside = np.clip(distance_transform_edt(prominences) / GROW_PX, 0, 1).astype(np.float32)
    inside = torch.from_numpy(inside).to(log_all.device)
    # Right at the moon, `log_corona` is only a filling. Include the difference to the real image,
    # or the details there would be lost.
    at_moon = ((rings.radius + FILL_MARGIN_PX - rings.distance) / 2).clamp(0, 1)
    excess = torch.maximum(inside, at_moon) * ~no_data * (log_all - log_corona)

    # Above the knee, continue with a slope of 1/4 and level off.
    above = (excess - PROMINENCE_KNEE).clamp(min=0)
    limited = PROMINENCE_RANGE * (1 - torch.exp(-above / (4 * PROMINENCE_RANGE)))
    return excess - above + limited


def _lower_hull(x, y):
    """The curve that a string would follow if it was pulled tight below the points.

    x, y:     (n,) float64 arrays, x increasing
    returns:  (n,) float64 array, the curve at x, never above y
    """
    hull = []           # indices of the points that the string touches
    for n in range(len(x)):
        # Drop the last point unless it is below the line from the one before it to the new one.
        while len(hull) > 1:
            a, b = hull[-2:]
            if (y[b] - y[a]) * (x[n] - x[a]) < (y[n] - y[a]) * (x[b] - x[a]):
                break
            hull.pop()
        hull.append(n)
    return np.interp(x, x[hull], y[hull])


def _darken_dark_areas(gray, rings):
    """Step 4: remove the bump where the dark areas get brighter with the distance, then darker.

    gray:     (H, W) float32 tensor, 0 .. 1
    rings:    Rings
    returns:  (H, W) float32 tensor, 0 .. 1; only pixels below the median of their ring change
    """
    r, dark = rings.quantile(gray, DARK_QUANTILE, DARK_RING_PX)
    _, median = rings.quantile(gray, 0.5, DARK_RING_PX)
    used = ((r > rings.radius + DARK_FROM_PX)
            & (r < min(DARK_TO_RADII * rings.radius, rings.last_complete)))
    r = r[used]
    dark, median = (smooth_profile(r, y[used], DARK_SIGMA)(r) for y in (dark, median))

    # A string below the curve cuts off the bump. Beyond its lowest point leave everything as it is.
    target = _lower_hull(r, dark)
    lowest = np.argmin(target)
    target[lowest:] = dark[lowest:]

    def image(values, beyond):
        return rings.to_image(lambda rr: np.interp(rr, r, values, right=beyond))

    too_bright = image(dark - target, beyond=0.0)
    dark_img, median_img = image(dark, beyond=dark[-1]), image(median, beyond=median[-1])
    # 0 at the median and above, 1 at the dark value: that is where all of it is subtracted.
    x = ((median_img - gray) / (median_img - dark_img).clamp(min=1e-4)).clamp(min=0)
    return (gray - too_bright * x * x * (1 + DARK_KNEE) / (x + DARK_KNEE)).clamp(0, 1)


def make_gray(merged, image_infos):
    """All four steps.

    merged:       (H, W) float32 array, brightness, NO_DATA where unknown
    image_infos:  list of ImageInfo, the merged lights
    returns:
      gray         (H, W) float32 array, 0 .. 1, the finished image, the moon is 0
      corona       (H, W) float32 array, 0 .. 1, the same without prominences, continued behind
                   them and into the moon
      prominences  (H, W) float32 array, what to add to `corona` for the finished image: the
                   prominences, and the details right at the moon; can be negative
    """
    rings = moon_rings(merged, image_infos)
    no_data = torch.from_numpy(merged == NO_DATA).to(rings.distance.device)
    evened_corona, evened_all, is_prominence, signal_fraction = even_out(merged, rings)

    log_corona = reduce_contrast(evened_corona, no_data, rings)
    # That changed the means of the rings a little. Make them 0 again.
    log_corona = log_corona - rings.to_image(rings.mean_profile(log_corona))
    # The same correction for the image with prominences.
    log_all = evened_all + (log_corona - evened_corona)

    # Fill again, because the correction changed the surroundings.
    log_corona = fill_corona(log_corona, is_prominence, rings)
    excess = _prominence_excess(log_all, log_corona, is_prominence, no_data, rings)
    corona = _to_gray(log_corona, signal_fraction)
    prominences = _to_gray(log_corona + excess, signal_fraction) - corona

    corona = _darken_dark_areas(corona, rings)
    gray = torch.where(no_data, 0.0, (corona + prominences).clamp(0, 1))
    return tuple(x.cpu().numpy() for x in (gray, corona, prominences))
