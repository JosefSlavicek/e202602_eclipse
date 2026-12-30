"""Find the prominences: bright patches of hot gas close to the moon's edge.

They are up to 10 times brighter than the corona. A pixel belongs to one if it is clearly brighter
than the corona usually is on the same ring, to both sides of it.

`rings` describes a disk that covers all pixels without data. It is a bit larger than the moon, so
some pixels inside of it, near its edge, do have data.

Tensors are on the GPU.
"""

import numpy as np
import torch
from scipy.ndimage import binary_dilation, label

# Prominences are searched up to this distance from the disk.
MAX_PROMINENCE_DISTANCE_PX = 50.0
# Two searches, for big and for small prominences. The three numbers mean:
#   each pixel is compared with its ring up to this many degrees to both sides,
#   connected pixels are a patch if each is brighter than usual by more than this, in ln,
#   and the patch counts if its brightest pixel exceeds this.
SEARCHES = ((30.0, 0.4, 0.8), (3.0, 0.10, 0.2))
# Each patch is grown by this, to include its blurred edge.
GROW_PX = 4
# Inside of the disk, the corona is limited by a line that is fitted to this many pixels outside.
OUTSIDE_PX = 12


def _excess(log_img, no_data, rings, half_width):
    """How much brighter each pixel is than the median of the piece of its ring around it.

    log_img:     (H, W) float32 tensor, ln(brightness)
    no_data:     (H, W) bool tensor, True where unknown
    rings:       Rings
    half_width:  float, the piece of the ring is +- this many degrees
    returns:     (H, W) float32 tensor, difference in ln; 0 without data or too far from the disk
    """
    r_from = float(rings.distance[~no_data].min()) - 1.0
    r_to = rings.radius + MAX_PROMINENCE_DISTANCE_PX
    polar, r = rings.to_polar(log_img, r_from, r_to + 2, 1.0)
    known = rings.to_polar((~no_data).float(), r_from, r_to + 2, 1.0)[0] > 0.999
    polar = torch.where(known, polar, torch.nan)

    half = round(half_width / 360 * polar.shape[1])
    windows = torch.cat([polar[:, -half:], polar, polar[:, :half]], dim=1)      # close the circle
    windows = windows.unfold(1, 2 * half + 1, 1)
    usual = windows.nanmedian(dim=2).values
    # Unknown where less than about a quarter of the window has data. There, continue the two rows
    # further out in a straight line.
    usual[windows.isfinite().sum(dim=2) <= half // 2] = torch.nan
    for row in range(len(r) - 3, -1, -1):
        continued = 2 * usual[row + 1] - usual[row + 2]
        usual[row] = torch.where(usual[row].isfinite(), usual[row], continued)

    # Very close to the moon there can be a long bright arc, which even raises the median. So
    # inside of the disk it must not be above a straight line fitted outside.
    outside = (r >= rings.radius) & (r <= rings.radius + OUTSIDE_PX)
    x = (r - r[outside].mean()).view(-1, 1)
    slope = (x[outside] * usual[outside]).sum(dim=0) / (x[outside] ** 2).sum()
    line = usual[outside].mean(dim=0) + x * slope
    usual = torch.where((r < rings.radius).view(-1, 1), torch.minimum(usual, line), usual)

    excess = log_img - rings.from_polar(usual, r)
    return torch.where(no_data | (rings.distance > r_to), 0.0, excess)


def find_prominences(log_img, no_data, rings):
    """Where the prominences are.

    log_img:  (H, W) float32 tensor, ln(brightness)
    no_data:  (H, W) bool tensor, True where unknown
    rings:    Rings
    returns:  (H, W) bool array, True on prominences
    """
    mask = np.zeros(log_img.shape, dtype=bool)
    for half_width, min_excess, min_peak in SEARCHES:
        excess = _excess(log_img, no_data, rings, half_width).cpu().numpy()
        patches, _ = label(excess > min_excess)
        mask |= np.isin(patches, np.unique(patches[excess > min_peak]))
    i, j = np.ogrid[-GROW_PX:GROW_PX + 1, -GROW_PX:GROW_PX + 1]
    return binary_dilation(mask, structure=i ** 2 + j ** 2 <= GROW_PX ** 2)
