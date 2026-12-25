"""Blur helpers for the flat-field fit: group averaging and the masked blur.

This module holds the tensor math the fit is built from: a reflect-padded, separable
Gaussian blur (fp32, matching scipy's reflect mode), the masked blur that ignores
overburned pixels, the per-exposure-group weighted average, and the weight mask that
zeroes pixels whose neighborhood is mostly overburned. Plain tensor code, no file IO.
The fit itself lands in a later round.
"""

import numpy as np
import torch
import torch.nn.functional as F

# Decoded raw fraction counting as saturated (same convention as the rawprep mask).
OVERBURN_HI = 0.99
# Gaussian sigma that separates smooth vignetting (left out of the correction) from
# dust/pixel-sensitivity artefacts (kept in); also used for neighborhood overburn density.
FLAT_HIGHPASS_SIGMA_PX = 64.0
# A pixel's weight is zeroed in an exposure group if more than this fraction of its
# Gaussian-weighted neighborhood (same sigma) was invalid across that group's frames.
NEIGHBORHOOD_OVERBURN_FRAC_MAX = 0.10
# The blur is a smooth estimate, not high-precision data; fp32 was ~100x faster than fp64
# on this GPU (measured: scipy CPU 4.7s vs fp64 GPU 1.8s vs fp32 GPU 0.02s). Fit sums stay fp64.
_BLUR_DTYPE = torch.float32


def _default_device() -> torch.device:
    # No CPU fallback: this pipeline runs for hours on a hi-end GPU, a CPU pass would
    # never finish and the user would only find out hours in. Fail fast instead.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required -- no GPU is visible to PyTorch.")
    return torch.device("cuda")


def _reflect101_index(size, pad, device, side):
    """PORT OF scipy.ndimage mode="reflect" edge padding, torch version.

    Source index for each of `pad` positions just outside [0, size), matching scipy's
    mode="reflect" (edge value duplicated: d c b a | a b c d | d c b a)."""
    k = torch.arange(1, pad + 1, device=device)
    period = 2 * size
    kk = (k - 1) % period + 1
    if side == "left":
        idx = torch.where(kk <= size, kk - 1, period - kk)
        return idx.flip(0)   # farthest first .. nearest (position -1) last
    idx = torch.where(kk <= size, size - kk, kk - size - 1)
    return idx                # nearest (position size) first .. farthest last


def _reflect_pad_1d(x, pad, dim):
    """PORT OF scipy's mode="reflect" padding (same family as `_reflect101_index`).

    Pad `x` along `dim` by `pad` on each side with `_reflect101_index`."""
    if pad == 0:
        return x
    size = x.shape[dim]
    left = x.index_select(dim, _reflect101_index(size, pad, x.device, "left"))
    right = x.index_select(dim, _reflect101_index(size, pad, x.device, "right"))
    return torch.cat([left, x, right], dim=dim)


def _gaussian_kernel_1d(sigma, device, dtype, truncate=4.0):
    """PORT OF scipy.ndimage.gaussian_filter1d, torch version.

    Same kernel scipy builds by default: truncated at `truncate` standard deviations,
    normalized to sum to 1."""
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def _gaussian_blur_2d(x, sigma):
    """PORT OF scipy.ndimage.gaussian_filter (mode="reflect"), torch/GPU version.

    Separable Gaussian blur via two 1-D conv2d passes, reflect101-padded. Runs in
    `x`'s dtype -- fp32 on GPU, where it's ~100x faster than scipy's fp64 CPU path."""
    kernel = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    radius = kernel.shape[0] // 2
    xp = _reflect_pad_1d(x, radius, dim=1)
    xp = _reflect_pad_1d(xp, radius, dim=0)
    xp = xp.unsqueeze(0).unsqueeze(0)      # (1, 1, H+2r, W+2r)
    x_h = F.conv2d(xp, kernel.view(1, 1, 1, -1))
    x_v = F.conv2d(x_h, kernel.view(1, 1, -1, 1))
    return x_v.squeeze(0).squeeze(0)


def _masked_blur_t(y, valid, sigma):
    """Gaussian blur of `y` that ignores invalid (overburned) pixels -- they don't
    pull down their neighbors' blur, and the border is mirror-padded, not zero-padded.
    Dead pixels (no valid neighbors in the window) get near-zero output."""
    orig_dtype = y.dtype
    y32 = y.to(_BLUR_DTYPE)
    valid_f = valid.to(_BLUR_DTYPE)
    num = _gaussian_blur_2d(y32 * valid_f, sigma)
    den = _gaussian_blur_2d(valid_f, sigma)
    den_safe = torch.where(den > 1e-6, den, torch.ones_like(den))
    return (num / den_safe).to(orig_dtype)


def _group_weights_t(bad_frac, valid_group, sigma, frac_max):
    """Per-pixel weight for one exposure group's blur: 0 where the pixel had no valid
    frames in the group at all, and 0 wherever the Gaussian-weighted neighborhood was
    mostly invalid too (a blur near a bad cluster is unreliable even if this pixel is fine)."""
    local_frac = _gaussian_blur_2d(bad_frac.to(_BLUR_DTYPE), sigma).to(torch.float64)
    zero = local_frac.new_zeros(())
    one = local_frac.new_ones(())
    return torch.where(~valid_group | (local_frac > frac_max), zero, one)


def _group_average_t(raw_frames, t, dark_bias_t, dark_rate_t, overburn_hi, device):
    """Per-pixel weighted mean of one exposure group's raw flat frames.

    Each frame's own overburn pixels are excluded from that pixel's mean, not merely
    down-weighted. Returns (avg_x, valid_group, bad_frac, n_overburn_total): avg_x is
    dark-subtracted (if the dark model is given) and 0 where valid_group is False;
    bad_frac is the fraction of this group's frames invalid at each pixel."""
    sum_w = sum_wx = None
    n = 0
    n_overburn_total = 0
    for raw in raw_frames:
        x = torch.as_tensor(np.asarray(raw, dtype=np.float64), device=device)
        overburn = x >= overburn_hi            # raw decode, before dark subtraction
        n_overburn_total += int(overburn.sum().item())

        if dark_bias_t is not None:
            x = x - (dark_bias_t + dark_rate_t * float(t))

        valid = (~overburn).to(torch.float64)
        if sum_w is None:
            sum_w = torch.zeros_like(x)
            sum_wx = torch.zeros_like(x)
        sum_w += valid
        sum_wx += valid * x
        n += 1

    valid_group = sum_w > 0                          # >=1 valid frame at this pixel
    sum_w_safe = torch.where(valid_group, sum_w, torch.ones_like(sum_w))
    avg_x = torch.where(valid_group, sum_wx / sum_w_safe, torch.zeros_like(sum_wx))
    bad_frac = 1.0 - sum_w / n                       # fraction of frames invalid at this pixel
    return avg_x, valid_group, bad_frac, n_overburn_total
