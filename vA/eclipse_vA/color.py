"""Merge the lights into one color image of the corona.

merge.py works with a single gray value per pixel. Here the lights are decoded again in color, and
merged with the same shifts, gains and weights. Only the ratios between red, green and blue are
used later. So there is no flat correction: it would change all three by the same factor.

The sun was low. There the atmosphere works like a weak prism: it shifts red and blue a fraction
of a pixel against green, in opposite directions. Without a correction, the moon's edge and the
prominences would have colored borders. So the shifts are measured in a merged color image, and
undone when the lights are merged again.

"Camera colors" are the red, green and blue values as the sensor sees them, without white balance.
Color images are (H, W, 3), positions are (i, j) = (row, column).
"""

import numpy as np
import rawpy
import torch
import torch.nn.functional as F
import tqdm
from scipy.ndimage import gaussian_filter

from eclipse_vA.darkcal import fit_dark_model
from eclipse_vA.flatcal import cuda_device
from eclipse_vA.inputs import decode_nef_rgb
from eclipse_vA.lightprep import load_light
from eclipse_vA.merge import BORDER_PX, fade_and_scale
from eclipse_vA.squares import move

# The overburn masks of the lights were not made from camera colors, so saturation is checked here
# again. A pixel is saturated if one of its colors is at least SATURATED (white is 1). Demosaicing
# spreads that to its neighbors, so pixels up to SATURATED_MARGIN_PX away are left out, too.
SATURATED = 0.93
SATURATED_MARGIN_PX = 2

# The color shifts are measured with every n-th light, that is enough, and in several rounds: each
# one measures what is left after the one before.
SHIFT_EVERY_NTH = 3
SHIFT_ROUNDS = 2
# They are measured in a ring: from this far outside of the moon's edge, to this many moon radii
# from its center.
SHIFT_MARGIN_PX = 40
SHIFT_MAX_RADII = 3.0
# Only structures between these sizes are compared, as in register.py.
FINE_SIGMA_PX = 3.0
COARSE_SIGMA_PX = 12.0


def _decode(path):
    """Decode a .NEF.

    returns:  (H, W, 3) float32 array, camera colors, 0 .. 1
    """
    return decode_nef_rgb(path, rawpy.ColorSpace.raw).astype(np.float32) / 65535.0


def _merge(image_infos, lights_dir, dark_model, edge_brightness_profile, color_shifts):
    """Merge lights in color, see merge.merge_lights.

    dark_model:    DarkModel, fitted to (H, W, 3) images
    color_shifts:  (3, 2) array, how far red, green and blue are shifted against green, (i, j) in
                   pixels; this is undone
    returns:       (H, W, 3) float32 array, camera colors per second, 0 where unknown; the border
                   is not cut off yet
    """
    device = cuda_device()
    bias, rate = (torch.from_numpy(x).to(device) for x in (dark_model.bias, dark_model.rate))
    total = torch.zeros(bias.shape, device=device, dtype=torch.float64)
    total_weight = torch.zeros_like(total)
    for ii in tqdm.tqdm(image_infos, desc="merge colors"):
        rgb = torch.from_numpy(dark_model.repair(_decode(ii.path))).to(device)
        saturated = (rgb.amax(dim=2) >= SATURATED).float()
        saturated = F.max_pool2d(saturated[None], 2 * SATURATED_MARGIN_PX + 1, stride=1,
                                 padding=SATURATED_MARGIN_PX)[0]
        overburn, weight = (torch.from_numpy(load_light(lights_dir, ii, name)).to(device)
                            for name in ("overburn", "weight"))
        weight = weight * ~overburn * (1 - saturated)

        brightness = (rgb - bias - rate * ii.exposure_time) / ii.exposure_time
        fade, scale = fade_and_scale(ii, edge_brightness_profile, weight.shape, device)
        factor = fade * ii.exposure_time
        for c in range(3):
            # Minus, because this undoes the shift of the color.
            shift = np.subtract(ii.shift, color_shifts[c])
            total[..., c] += factor * move(weight * brightness[..., c], shift) / scale
            total_weight[..., c] += factor * move(weight, shift)
    merged = torch.where(total_weight > 0, total / total_weight, 0.0)
    return merged.float().cpu().numpy()


def _measure_color_shifts(rgb, center, radius):
    """How far red and blue are shifted against green.

    rgb:      (H, W, 3) float32 array, see _merge
    center:   (i, j) of the average moon, floats in pixels
    radius:   float, of the moon in pixels
    returns:  (3, 2) float64 array, (i, j) in pixels for red, green and blue; green is 0
    """
    half = int(SHIFT_MAX_RADII * radius) + 100          # a square with some space for the blurs
    corner = np.array(center).astype(int) - half
    square = rgb[corner[0]:corner[0] + 2 * half, corner[1]:corner[1] + 2 * half]
    x = np.arange(2 * half)
    distance = np.hypot(x[:, None] + corner[0] - center[0], x + corner[1] - center[1])
    used = (distance > radius + SHIFT_MARGIN_PX) & (distance < SHIFT_MAX_RADII * radius)

    def structures(img):
        return gaussian_filter(img, FINE_SIGMA_PX) - gaussian_filter(img, COARSE_SIGMA_PX)

    # A structure should have the same shape in the logarithms of all colors.
    logs = np.log(np.maximum(square.astype(np.float64), 1e-5))
    red, green, blue = (structures(logs[..., c]) for c in range(3))

    def shift_against_green(color):
        # If a color is shifted by a small (si, sj), it differs from green by minus (si, sj)
        # times the slope of the image. The third column allows for more or less contrast than
        # green.
        slope_i, slope_j = np.gradient((color + green) / 2)
        effects = np.stack([-slope_i[used], -slope_j[used], green[used]], axis=1)
        difference = (color - green)[used]
        good = np.ones(len(difference), dtype=bool)
        for _ in range(4):
            fit = np.linalg.lstsq(effects[good], difference[good], rcond=None)[0]
            # Next time without the pixels that fit badly.
            misfit = np.abs(difference - effects @ fit)
            good = misfit < 4 * np.median(misfit)
        return fit[:2]      # without the contrast

    return np.array([shift_against_green(red), (0.0, 0.0), shift_against_green(blue)])


def merge_colors(image_infos, lights_dir, dark_dir, edge_brightness_profile):
    """The merged color image.

    image_infos:              list of ImageInfo, the merged lights
    lights_dir:               folder of the prepared lights
    dark_dir:                 folder of the darks
    edge_brightness_profile:  (n,) float64 array, see moon_edge.measure_dimming
    returns:                  (H, W, 3) float32 array, camera colors per second, 0 where unknown;
                              same size and position as the image of merge.merge_lights
    """
    dark_model = fit_dark_model(dark_dir, _decode)
    center = np.mean([np.add(ii.moon[:2], ii.shift) for ii in image_infos], axis=0)

    color_shifts = np.zeros((3, 2))
    for _ in range(SHIFT_ROUNDS):
        # The shifts known so far are undone in here, so this measures what is left.
        rgb = _merge(image_infos[::SHIFT_EVERY_NTH], lights_dir, dark_model,
                     edge_brightness_profile, color_shifts)
        color_shifts += _measure_color_shifts(rgb, center, image_infos[0].moon[2])
    for name, (i, j) in zip(("red", "blue"), color_shifts[[0, 2]]):
        print(f"colors: {name} is shifted by ({i:+.2f}, {j:+.2f}) px against green, corrected")

    rgb = _merge(image_infos, lights_dir, dark_model, edge_brightness_profile, color_shifts)
    return rgb[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX]
