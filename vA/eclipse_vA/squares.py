"""Cut all lights to the same square around the average moon, and merge them into one image.

Shared by register.py and brightness.py, which both compare each light with the merged image.

Positions are (i, j) = (row, column).
"""

import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from eclipse_vA.lightprep import load_light

# Half of the side of the square, less if the image border is closer. It should hold
# the MAX_RADII circle of register.py, and some space for its blurs.
HALF_SIDE_PX = 1100
# The merged image does not use pixels of a light on its moon, or this close to its edge.
MERGE_MOON_MARGIN_PX = 6.0


def _move(img, shift):
    """`img` moved by `shift`, bilinear, 0 where it comes from outside of the image."""
    H, W = img.shape
    i = torch.arange(H, device=img.device, dtype=torch.float32) - float(shift[0])
    j = torch.arange(W, device=img.device, dtype=torch.float32) - float(shift[1])
    # grid_sample wants (j, i), scaled to -1 .. 1.
    i, j = torch.meshgrid(2.0 * i / (H - 1) - 1.0, 2.0 * j / (W - 1) - 1.0, indexing="ij")
    return F.grid_sample(img[None, None], torch.stack([j, i], dim=-1)[None], mode="bilinear",
                         padding_mode="zeros", align_corners=True)[0, 0]


def distance_from(center, size, device):
    """Distance of each pixel of the square from `center`."""
    x = torch.arange(size, device=device, dtype=torch.float32)
    return torch.hypot(x.view(-1, 1) - float(center[0]), x.view(1, -1) - float(center[1]))


class LightSquare:
    """One light, cut to the square at `corner`. Positions are relative to that corner."""

    def __init__(self, lights_dir, ii, corner, size, moon_radius):
        square = np.s_[corner[0]:corner[0] + size, corner[1]:corner[1] + size]

        def load(name):
            return torch.from_numpy(load_light(lights_dir, ii, name)[square].copy())

        self.name = ii.path.name
        self.exposure_time = ii.exposure_time
        self.brightness = load("corrected") / ii.exposure_time      # per second
        self.usable = (~load("overburn")).float()
        self.weight = load("weight")
        self.moon = np.subtract(ii.moon[:2], corner)
        self.moon_radius = moon_radius

    def moved(self, shift, device):
        """(brightness, usable, weight, distance from the moon's edge), moved by `shift`.

        The distance is negative on the moon."""
        brightness, usable, weight = (
            _move(x.to(device), shift) for x in (self.brightness, self.usable, self.weight))
        distance = distance_from(self.moon + shift, len(brightness), device) - self.moon_radius
        # After interpolation, 1 means that all pixels it came from were usable.
        return brightness, usable > 0.999, weight, distance


def load_squares(image_infos, lights_dir):
    """Cut the same square out of every light. All get the median moon radius."""
    moon_radius = float(np.median([ii.moon[2] for ii in image_infos]))
    center = np.mean([ii.moon[:2] for ii in image_infos], axis=0)
    to_border = min(*center, image_infos[0].height - center[0], image_infos[0].width - center[1])
    half = int(min(HALF_SIDE_PX, to_border - 1))
    corner = center.astype(int) - half
    return [LightSquare(lights_dir, ii, corner, 2 * half, moon_radius)
            for ii in tqdm.tqdm(image_infos, desc="load lights")]


def merge(lights, shifts, gains, device):
    """The merged brightness per second, and a mask of where it is known.

    Each light is moved by its shift and divided by its gain. Lights with gain NaN are left out.
    """
    total = total_weight = 0.0
    for light, shift, gain in zip(lights, shifts, gains):
        if np.isnan(gain):
            continue
        brightness, usable, weight, distance = light.moved(shift, device)
        weight = (weight * (usable & (distance > MERGE_MOON_MARGIN_PX))).double()
        weight = weight * light.exposure_time       # longer exposures are less noisy
        total = total + weight * (brightness / float(gain))
        total_weight = total_weight + weight
    merged = (total / total_weight.clamp(min=1e-12)).float()
    # Never 0 or less, because the callers divide by it or take its logarithm.
    return merged.clamp(min=1e-6), total_weight > 0
