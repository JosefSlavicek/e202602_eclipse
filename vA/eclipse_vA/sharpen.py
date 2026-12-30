"""Sharpen the gray image, so that the fine structures of the corona stand out.

Unsharp masking: the detail is what an image loses when it is blurred. So, to enhance details, we
can subtract the blurred image from the original one, multiply this difference (which contains the
details) by some coefficient, and add it back to the original image. But doing only this would
enhance not only the desired corona structures, but the noise too.

To make the corona structures prominent, we use another trick, based on the fact that they are
(curved) lines. The Fourier spectrum of a linear structure looks like a line through the center of
the FFT plane. So, to enhance linear structures, we can enhance those pixels of the FFT which are
a continuation of a strong ray from the center of the FFT plane. And to get rid of the noise, we
can (after this enhancement of linear structures) throw away the points of the FFT with a low
amplitude.

So, the algorithm is:
  1. Cut the detail into tiles that overlap a lot, and take the FFT of each. It shows the tile as
     a sum of waves. A structure of the corona consists of few strong waves, noise of many weak
     ones.
  2. Make each wave stronger if somewhat longer waves in the same direction are strong, too. That
     is typical of a structure.
  3. Keep only the strongest waves, and put the tiles together again.

This is done for blurs of different widths, for structures of different sizes. The prominences are
bright and rich in contrast already, they get a mild unsharp mask without all this.

Images are (H, W) arrays. Only the noise removal uses the GPU, tensors are there.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from scipy.ndimage import gaussian_filter

# Sigma of each blur in pixels, and how many times its detail is added.
SCALES = ((1.0, 12.0), (2.0, 6.9282), (4.0, 4.0))
# The tiles are squares with this side, this far apart.
TILE_PX = 256
TILE_DISTANCE_PX = 8
# A tile has full weight up to this fraction of the distance from its center to its side. From
# there on, the weight goes down to 0 at its corners.
FULL_WEIGHT = 0.667
# Step 2 looks at this many rows of the polar image (see WaveFilter). They are half a pixel apart.
N_LONGER = 32
# The part of the waves that is kept: the first value for tiles with their center on the moon, the
# second one for those at least this many moon radii from its center, where noise dominates.
KEPT_AT_MOON = 0.10
KEPT_FAR_OUT = 0.002
FAR_OUT_RADII = 7.0

PROMINENCE_SIGMA_PX = 2.0
PROMINENCE_WEIGHT = 2.5


def _tile_window():
    """The weight of each pixel of a tile.

    returns:  (TILE_PX, TILE_PX) float32 array, 0 .. 1
    """
    x = np.arange(TILE_PX) - (TILE_PX - 1) / 2
    r = np.hypot(x[:, None], x)
    r_full = FULL_WEIGHT * TILE_PX / 2
    t = np.clip((r - r_full) / (r.max() - r_full), 0, 1)
    return (0.5 * (1 + np.cos(np.pi * t))).astype(np.float32)


class WaveFilter:
    """Removes the noise from a tile: the FFT, and steps 2 and 3. Made once, used for all tiles.

    An FFT is an image, too: each pixel is a wave, and its amplitude says how strong the wave is.
    The longest wave is in the center, and the further from there, the shorter the wave. The
    direction from the center is that of the wave.

    The amplitudes are also used as a polar image: one row per distance, one column per direction.
    Half a circle is enough, because they are the same on both sides of the center.
    """

    def __init__(self, device):
        # The middle of the tile. The longest wave is really at TILE_PX / 2, half a pixel further.
        center = (TILE_PX - 1) / 2
        r_max = TILE_PX / 2 * math.sqrt(2)
        self.n_r, self.n_angles = math.ceil(2 * r_max), math.ceil(2 * math.pi * r_max)

        # Where each pixel of the polar image is in the FFT ...
        r = torch.arange(self.n_r, device=device, dtype=torch.float32) * r_max / (self.n_r - 1)
        angle = torch.arange(self.n_angles, device=device, dtype=torch.float32) + 0.5
        angle = angle * math.pi / self.n_angles
        self.to_polar = self._grid(center + r[:, None] * torch.sin(angle),
                                   center + r[:, None] * torch.cos(angle), TILE_PX, TILE_PX)

        # ... and the other way around. The polar image has only the half with i > 0. For i < 0,
        # use the opposite point (-i, -j).
        x = torch.arange(TILE_PX, device=device, dtype=torch.float32) - center
        i, j = torch.meshgrid(x, x, indexing="ij")
        r = torch.sqrt(i ** 2 + j ** 2)
        angle = torch.atan2(i.abs(), torch.where(i < 0, -j, j))
        self.from_polar = self._grid(r / r_max * (self.n_r - 1),
                                     angle * self.n_angles / math.pi - 0.5,
                                     self.n_r, self.n_angles)

    @staticmethod
    def _grid(i, j, H, W):
        """Positions as grid_sample wants them: (j, i), scaled to -1 .. 1."""
        return torch.stack([2 * j / (W - 1) - 1, 2 * i / (H - 1) - 1], dim=-1)[None]

    def _add_longer(self, amplitude):
        """Step 2: add to each amplitude the median of the longer waves next to it.

        These are the ones in the same direction from the center.

        amplitude:  (TILE_PX, TILE_PX) float32 tensor
        returns:    (TILE_PX, TILE_PX) float32 tensor
        """
        polar = F.grid_sample(amplitude[None, None], self.to_polar, mode="bilinear",
                              padding_mode="zeros", align_corners=True)[0, 0]
        # Row 0 is the center in all directions: the longest wave.
        polar[0] = amplitude[TILE_PX // 2, TILE_PX // 2]
        longer = torch.empty_like(polar)
        # The first rows have fewer longer ones. They all get the median of these first rows.
        longer[:N_LONGER] = polar[:N_LONGER].median(dim=0).values
        longer[N_LONGER:] = polar.unfold(0, N_LONGER, 1)[:-1].median(dim=2).values
        return F.grid_sample((polar + longer)[None, None], self.from_polar, mode="bilinear",
                             padding_mode="border", align_corners=True)[0, 0]

    def __call__(self, tile, kept_part):
        """Remove the noise.

        tile:       (TILE_PX, TILE_PX) float32 tensor
        kept_part:  float, 0 .. 1, the part of the waves to keep
        returns:    (TILE_PX, TILE_PX) float32 tensor
        """
        waves = torch.fft.fftshift(torch.fft.fft2(tile))
        strength = self._add_longer(waves.abs())
        # What is above the limit is the new amplitude, so there is no sudden jump. The phase stays.
        limit = torch.quantile(strength, 1 - kept_part)
        waves = torch.polar((strength - limit).clamp(min=0), waves.angle())
        # The result is a bit complex, because opposite waves were not changed exactly alike.
        return torch.fft.ifft2(torch.fft.ifftshift(waves)).real


def _kept_part(center_i, center_j, rings):
    """Which part of its waves a tile keeps, less the further it is from the moon.

    center_i, center_j:  floats, center of the tile in pixels
    rings:               Rings
    returns:             float, KEPT_FAR_OUT .. KEPT_AT_MOON
    """
    radii = math.hypot(center_i - rings.center[0], center_j - rings.center[1]) / rings.radius
    t = min(max((FAR_OUT_RADII - radii) / (FAR_OUT_RADII - 1), 0), 1)
    return KEPT_FAR_OUT * (KEPT_AT_MOON / KEPT_FAR_OUT) ** t


def _remove_noise(detail, rings, name):
    """All three steps for one detail image.

    detail:   (H, W) float32 array
    rings:    Rings
    name:     str, for the progress bar
    returns:  (H, W) float32 array
    """
    device = rings.distance.device
    detail = torch.from_numpy(detail).to(device)
    window = torch.from_numpy(_tile_window()).to(device)
    wave_filter = WaveFilter(device)
    H, W = detail.shape
    total, total_weight = torch.zeros_like(detail), torch.zeros_like(detail)
    for i in tqdm.tqdm(range(0, H - TILE_PX + 1, TILE_DISTANCE_PX), desc=name):
        for j in range(0, W - TILE_PX + 1, TILE_DISTANCE_PX):
            box = np.s_[i:i + TILE_PX, j:j + TILE_PX]
            half = (TILE_PX - 1) / 2
            kept_part = _kept_part(i + half, j + half, rings)
            # The window is used twice: before the FFT, to make the edges of the tile weaker, and
            # as the weight when the tiles are put together. Only the second one is divided out
            # below, so the detail gets about 12 % weaker.
            total[box] += wave_filter(detail[box] * window, kept_part) * window
            total_weight[box] += window
    # A few pixels at the image border may be in no tile. They have no detail.
    return (total / total_weight.clamp(min=1e-9)).cpu().numpy()


def _sharpen_prominences(prominences, no_data):
    """A mild unsharp mask.

    prominences:  (H, W) float32 array, see `sharpen`
    no_data:      (H, W) bool array, True where the merged image is unknown
    returns:      (H, W) float32 array
    """
    known = (~no_data).astype(np.float32)
    blurred = (gaussian_filter(prominences * known, PROMINENCE_SIGMA_PX)
               / np.maximum(gaussian_filter(known, PROMINENCE_SIGMA_PX), 1e-3))
    detail = np.where(prominences != 0, prominences - blurred, 0)
    # Do not go below 0, or below the old value where that was negative already.
    return np.maximum(prominences + PROMINENCE_WEIGHT * detail, np.minimum(prominences, 0))


def sharpen(corona, prominences, no_data, rings):
    """The sharpened gray image.

    corona:       (H, W) float32 array, 0 .. 1, see make_gray in gray.py
    prominences:  (H, W) float32 array, what to add to the corona: prominences, and details right
                  at the moon; can be negative
    no_data:      (H, W) bool array, True where the merged image is unknown
    rings:        Rings
    returns:      (H, W) float32 array, 0 .. 1, the moon is 0
    """
    sharpened = corona + _sharpen_prominences(prominences, no_data)
    for sigma, weight in SCALES:
        detail = corona - gaussian_filter(corona, sigma, mode="nearest")
        sharpened += weight * _remove_noise(detail, rings, f"sharpen, {sigma:.0f} px")
    return np.where(no_data, 0, sharpened.clip(0, 1))
