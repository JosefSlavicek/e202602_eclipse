"""Thin rings around the moon: measure the brightness on them, and turn it back into an image.

A profile is a function f(r): it gives a value for each distance r from the moon's center, in
pixels. Both r and the values are float arrays of the same shape (n,). Profiles are smoothed over
ln(r) instead of r, so a smoothing width is a fraction of the radius: fine near the moon, coarser
further out.

Images are (H, W) float32 tensors on the GPU, positions are (i, j) = (row, column).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

# Rings are measured from this far outside of the moon, so that no pixel on it is involved.
MARGIN_PX = 2.0
# Further out, the image border cuts the rings. A ring is complete if at least this part of it is
# inside of the image.
MIN_COMPLETE = 0.97
# Measured values are used up to this fraction of the radius of the first incomplete ring. From
# there on, profiles continue as a straight line over ln(r).
USED_FRACTION = 0.97
# The line is fitted to the last part of the measured values, from this fraction of that radius on.
EXTEND_FIT_FROM = 0.8
# Distance between the values of a profile over ln(r).
LOG_STEP = 0.002
# mean_profile: rows of samples are this far apart. The innermost rows are partly outside of the
# measured area. Their mean is unreliable, so a row counts only if this part of it is inside.
ROW_STEP_PX = 0.5
MIN_ROW_KNOWN = 0.95


def _resample(x, y):
    """Interpolate y(x) to a constant step of LOG_STEP.

    x, y:     (n,) arrays, x increasing
    returns:  new x and y, (m,) float64 arrays
    """
    grid = np.arange(x[0], x[-1] + LOG_STEP, LOG_STEP)
    return grid, np.interp(grid, x, y)


def smooth_profile(r, values, sigma):
    """The profile through some points, blurred.

    r, values:  (n,) arrays, radii in pixels and the value at each
    sigma:      float, width of the blur in ln(r)
    returns:    profile
    """
    x, y = _resample(np.log(r), values)
    y = gaussian_filter1d(y, sigma / LOG_STEP, mode="nearest")
    return lambda rr: np.interp(np.log(np.maximum(rr, r[0])), x, y)


class Rings:
    """The rings of an image of the given shape around a disk with this center and radius.

    In this file the disk is called the moon. It is a bit larger than the real one, because it
    covers all pixels without data.

    shape:     (H, W)
    center:    (i, j), floats in pixels
    radius:    float, in pixels
    device:    the GPU

    distance:  (H, W) float32 tensor, of each pixel from the center
    angle:     (H, W) float32 tensor, of each pixel around the center, -pi .. pi
    measured:  (H, W) bool tensor, True outside of the moon
    last_complete:  float, measured values are used up to this radius
    """

    def __init__(self, shape, center, radius, device):
        self.shape, self.center, self.radius = shape, center, radius
        i = torch.arange(shape[0], device=device, dtype=torch.float32).view(-1, 1) - center[0]
        j = torch.arange(shape[1], device=device, dtype=torch.float32).view(1, -1) - center[1]
        self.distance = torch.sqrt(i ** 2 + j ** 2)
        self.angle = torch.atan2(i, j)
        self.measured = self.distance > radius + MARGIN_PX
        self.last_complete = USED_FRACTION * self._first_incomplete()

    def _first_incomplete(self):
        """Radius of the first ring that the image border cuts, a float in pixels."""
        pixels = torch.bincount(self.distance[self.measured].long()).cpu().numpy()
        r = np.arange(len(pixels)) + 0.5
        incomplete = pixels < MIN_COMPLETE * 2 * np.pi * r
        # Not right at the moon, where the rings are cut by `measured`.
        return r[(r > self.radius + 10) & incomplete][0]

    # --- polar images: one row per radius, one column per angle

    def to_polar(self, img, r_from, r_to, step):
        """Sample an image along circles, bilinear.

        img:           (H, W) float32 tensor
        r_from, r_to:  floats, first and last radius in pixels
        step:          float, distance between the samples in pixels
        returns:       (n_radii, n_angles) float32 tensor, the polar image
                       (n_radii,) float32 tensor, the radius of each row
        """
        H, W = self.shape
        r = torch.arange(r_from, r_to + 1e-6, step, device=img.device, dtype=torch.float32)
        # Enough angles that the samples of the outermost row are `step` apart, too. A multiple
        # of 8, which is good for FFTs over the angle.
        n = math.ceil(2 * math.pi * r_to / step / 8) * 8
        angle = (torch.arange(n, device=img.device, dtype=torch.float32) + 0.5) / n
        angle = -math.pi + angle * 2 * math.pi
        i = self.center[0] + r.view(-1, 1) * torch.sin(angle)
        j = self.center[1] + r.view(-1, 1) * torch.cos(angle)
        # grid_sample wants (j, i), scaled to -1 .. 1.
        grid = torch.stack([2 * j / (W - 1) - 1, 2 * i / (H - 1) - 1], dim=-1)
        polar = F.grid_sample(img[None, None], grid[None], mode="bilinear",
                              padding_mode="border", align_corners=True)[0, 0]
        return polar, r

    def from_polar(self, polar, r):
        """The opposite of to_polar. Pixels closer or further than all rows get the nearest one.

        polar:    (n_radii, n_angles) float32 tensor
        r:        (n_radii,) float32 tensor, the radius of each row
        returns:  (H, W) float32 tensor
        """
        polar = torch.cat([polar[:, -1:], polar, polar[:, :1]], dim=1)      # close the circle
        H, W = polar.shape
        i = (self.distance - r[0]) / (r[1] - r[0])
        j = (self.angle + math.pi) / (2 * math.pi) * (W - 2) + 0.5
        grid = torch.stack([2 * j / (W - 1) - 1, 2 * i / (H - 1) - 1], dim=-1)
        return F.grid_sample(polar[None, None], grid[None], mode="bilinear",
                             padding_mode="border", align_corners=True)[0, 0]

    # --- profiles

    def to_image(self, profile):
        """Give each pixel the value that the profile has at its distance.

        returns:  (H, W) float32 tensor
        """
        step = 0.25
        r = np.arange(0, float(self.distance.max()) + 2, step)
        values = torch.from_numpy(profile(r).astype(np.float32)).to(self.distance.device)
        x = self.distance / step
        n = x.floor().long()
        return values[n] * (1 - (x - n)) + values[n + 1] * (x - n)

    def extended(self, profile):
        """The profile, replaced by a straight line over ln(r) where rings are incomplete.

        profile:  profile
        returns:  profile
        """
        end = self.last_complete
        r = np.linspace(EXTEND_FIT_FROM * end, end, 50)
        slope = np.polyfit(np.log(r), profile(r), 1)[0]
        return lambda rr: (profile(np.minimum(rr, end))
                           + slope * np.log(np.maximum(rr, end) / end))

    def quantile(self, img, q, width=1.0):
        """A quantile of the pixels of each ring.

        img:      (H, W) float32 tensor
        q:        float, 0 .. 1
        width:    float, of the rings in pixels
        returns:  (n_rings,) float64 array, the radii, and (n_rings,) float32 array, the quantiles
        """
        ring = (self.distance[self.measured] / width).long()
        values, order = img[self.measured].sort()
        # Sort by ring, and keep the values sorted inside of each ring.
        ring, by_ring = ring[order].sort(stable=True)
        values = values[by_ring]
        count = torch.bincount(ring)
        start = torch.cumsum(count, dim=0) - count
        # Leave out the innermost ring if its middle is not measured.
        first = math.ceil((self.radius + MARGIN_PX) / width - 0.5)
        r = torch.arange(first, len(count), device=img.device)
        n = start[r] + (q * (count[r] - 1).float()).round().long()
        return (r.cpu().numpy() + 0.5) * width, values[n].cpu().numpy()

    def median_profile(self, img):
        """The median of each ring, smoothed.

        img:      (H, W) float32 tensor
        returns:  profile
        """
        # The profile is steep and curved close to the moon, where a blur would change its shape.
        # A Savitzky-Golay filter follows it: it fits a curve to each piece of the profile.
        r, values = self.quantile(img, 0.5)
        x, y = _resample(np.log(r), values)
        y = savgol_filter(y, window_length=21, polyorder=3)

        def steep(rr):
            return np.interp(np.log(np.maximum(rr, r[0])), x, y)

        # What is left is flat, so now it can be blurred: a little near the moon, more outside.
        r, values = self.quantile(img - self.to_image(steep), 0.5)
        near, far = smooth_profile(r, values, 0.006), smooth_profile(r, values, 0.03)
        near_r, far_r = 1.15 * self.radius, 2.0 * self.radius

        def rest(rr):
            t = np.clip(np.log(np.maximum(rr, r[0]) / near_r) / np.log(far_r / near_r), 0, 1)
            return near(rr) * (1 - t) + far(rr) * t

        return self.extended(lambda rr: steep(rr) + rest(rr))

    def mean_profile(self, img):
        """The mean of each ring, exact, not smoothed.

        The merged image has faint rings of its own. Dividing by this profile removes them, a
        smooth profile would leave them in.

        img:      (H, W) float32 tensor
        returns:  profile
        """
        r_from, r_to = self.radius + MARGIN_PX, self.last_complete + 4
        polar, r = self.to_polar(img, r_from, r_to, ROW_STEP_PX)
        known = self.to_polar(self.measured.float(), r_from, r_to, ROW_STEP_PX)[0] > 0.999
        good = known.float().mean(dim=1) > MIN_ROW_KNOWN
        mean = torch.where(known, polar, torch.nan)[good].nanmean(dim=1).cpu().numpy()
        r = r[good].cpu().numpy()

        # Closer to the moon, continue as a straight line, but not too far into it.
        near = r < r[0] + 10
        slope = np.polyfit(r[near], mean[near], 1)[0]

        def profile(rr):
            inwards = np.minimum(np.maximum(rr, self.radius - 20) - r[0], 0)
            return np.interp(rr, r, mean) + slope * inwards

        return self.extended(profile)
