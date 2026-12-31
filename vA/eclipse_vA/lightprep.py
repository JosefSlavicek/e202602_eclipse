"""Prepare the lights (the eclipse photos) for everything that follows.

Each light is decoded once and saved as one .npz file with three (H, W) arrays:
  corrected  float32, brightness after repair of bad pixels, dark subtraction and flat correction
  overburn   bool, True at and right next to saturated pixels: the real brightness is lost
  weight     float32, how much to trust the pixel when frames are merged

`overburn` and `weight` are measured before the dark and flat corrections, which could move a
pixel across the saturation limit. They look at the brightest of R, G, B: in the corona G
saturates long before the mean of the three does.
"""

from pathlib import Path

import numpy as np
import tqdm
from scipy.ndimage import binary_dilation

from eclipse_vA.flatcal import OVERBURN_HI
from eclipse_vA.inputs import decode_nef_rgb, rgb_to_gray

# Demosaicing spreads a saturated sample into its neighbors, so the mask grows by this much.
OVERBURN_DILATE_PX = 2
# Width of the weight's ramp at each end, as a fraction of the range 0 .. OVERBURN_HI.
WEIGHT_TAPER_FRAC = 0.25
# Added to the weight, so that a pixel that is black in every frame still gets a merged value.
WEIGHT_FLOOR = 1.0e-4


def _overburn_mask(brightest):
    size = 2 * OVERBURN_DILATE_PX + 1
    return binary_dilation(brightest >= OVERBURN_HI, structure=np.ones((size, size), dtype=bool))


def _merge_weight(brightest):
    """1 for mid brightness, smoothly down to ~0 at black and at OVERBURN_HI."""
    u = brightest / OVERBURN_HI
    dist = np.minimum(u, 1.0 - u)      # distance to the nearer end of the range
    ramp = np.clip(dist / WEIGHT_TAPER_FRAC, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * ramp)) + WEIGHT_FLOOR


def _correct(gray, exposure_time, dark_model, flat_model):
    dark = dark_model.bias.astype(np.float64) + dark_model.rate.astype(np.float64) * exposure_time
    # apply_masked leaves bright pixels unchanged, see flatcal.py.
    return flat_model.apply_masked(gray - dark).astype(np.float32)


def _light_path(lights_dir, ii):
    return Path(lights_dir) / f"{ii.path.stem}.npz"


def load_light(lights_dir, ii, name):
    """One array of a prepared light: "corrected", "overburn" or "weight"."""
    with np.load(_light_path(lights_dir, ii)) as arrays:
        return arrays[name]


def prepare_lights(image_infos, out_dir, dark_model, flat_model):
    """Save the three arrays of every light to `out_dir`, overwriting existing files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ii in tqdm.tqdm(image_infos, desc="prepare lights"):
        rgb = dark_model.repair(decode_nef_rgb(ii.path).astype(np.float32))
        brightest = rgb.max(axis=2) / 65535.0
        np.savez(
            _light_path(out_dir, ii),
            corrected=_correct(rgb_to_gray(rgb), ii.exposure_time, dark_model, flat_model),
            overburn=_overburn_mask(brightest),
            weight=_merge_weight(brightest),
        )
