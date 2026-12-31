"""Flat field: remove the sensor's grid-like artifacts from dim pixels.

Flats are photos of an evenly lit, featureless surface. A pixel that differs from its
neighborhood there shows a defect of the camera, not of the scene. In our case that is
mostly the grid; there is essentially no dust.

Fitting, from the flats (`fit_flat_model`):
  1. Repair the bad pixels (darkcal.py) of each frame.
     Average the frames of each exposure time, leaving out overburned (saturated) samples.
     Subtract the dark signal, i.e. what the sensor reports without any light (darkcal.py).
  2. Blur the average. `blurred` is what the pixel would read without its defect, and
     `corr = blurred - average` is what must be added to the pixel to get there.
  3. Each exposure time gives the pixel one (blurred, corr) point, unless it is too bright
     or spoiled by overburn. Fit `corr = a + b*blurred + c*blurred**2` through them. `b`
     alone wouldn't do, the artifacts are not proportional to brightness.
The fit is against `blurred`, not against the average: the average has the pixel's noise in
it, and so does `corr`. The same noise on both sides would bias the fit.

Correcting a light, i.e. a real eclipse photo (`FlatModel.apply_masked`): `blurred` is
unknown here, because the scene is not featureless. We estimate it from the pixel itself.

Not corrected: bright pixels (see FLAT_MODEL_VALUE_THRESHOLD), and lens vignetting, which is
smooth and so stays in `blurred`.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from eclipse_vA.inputs import enumerate_frames, decode_nef_linear, get_info_from_exif

# Brightness is in the [0, 1] scale of the decoded frames.

# A sample at/above this is overburned.
OVERBURN_HI = 0.99
# Blur width: the artifacts are smaller than this, vignetting is much larger.
FLAT_HIGHPASS_SIGMA_PX = 64.0
# A pixel skips an exposure time if more than this fraction of its neighborhood is
# overburned, because `blurred` can't be trusted there.
NEIGHBORHOOD_OVERBURN_FRAC_MAX = 0.10
# Only a basic sanity check. What a pixel really needs is points from 3 exposure times.
MIN_FLAT_FRAMES = 3
# Largest correction allowed. The quadratic can run away outside the range it was fitted on.
FLAT_CORR_CLAMP = 0.05
# Points with `blurred` at/above this stay out of the fit, and pixels at/above this are not
# corrected. Fitting the whole range didn't work: the artifacts are nonlinear, it would take
# more flats and a stronger model. Correcting only the dim pixels was enough to remove them.
# The value is about the brightest pixel of our 0.02 s flats.
FLAT_MODEL_VALUE_THRESHOLD = 0.08
# The correction starts fading out at this fraction of the threshold and is gone at the
# threshold. A sudden stop would leave a visible edge in the image.
FLAT_FADE_START_FRAC = 0.75
# Precise enough for a blur, and ~100x faster than float64 on the GPU. The fit uses float64.
_BLUR_DTYPE = torch.float32


def cuda_device():
    # No CPU fallback on purpose: it would be hopelessly slow, better to stop right away.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required -- no GPU is visible to PyTorch.")
    return torch.device("cuda")


def _reflect_index(size, pad, device, side):
    """PORT OF scipy's mode="reflect" edge padding: d c b a | a b c d | d c b a.

    Returns the indices of the pixels to copy into the padding on one side. (F.pad can't be
    used, its "reflect" doesn't repeat the edge pixel.)"""
    k = torch.arange(1, pad + 1, device=device)      # distance from the edge
    period = 2 * size                                # a mirrored copy, a plain copy, repeat
    kk = (k - 1) % period + 1
    if side == "left":
        idx = torch.where(kk <= size, kk - 1, period - kk)
        return idx.flip(0)                           # the farthest position comes first
    return torch.where(kk <= size, size - kk, kk - size - 1)


def _reflect_pad_1d(x, pad, dim):
    """PORT OF scipy's mode="reflect" edge padding: extend `x` by `pad` on both ends of `dim`."""
    if pad == 0:
        return x
    size = x.shape[dim]
    left = x.index_select(dim, _reflect_index(size, pad, x.device, "left"))
    right = x.index_select(dim, _reflect_index(size, pad, x.device, "right"))
    return torch.cat([left, x, right], dim=dim)


def _gaussian_kernel_1d(sigma, device, dtype, truncate=4.0):
    """PORT OF the kernel in scipy.ndimage.gaussian_filter1d: cut off at `truncate` sigmas."""
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def _gaussian_blur_2d(x, sigma):
    """PORT OF scipy.ndimage.gaussian_filter(mode="reflect"): blur the rows, then the columns."""
    kernel = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    radius = kernel.shape[0] // 2
    xp = _reflect_pad_1d(x, radius, dim=1)
    xp = _reflect_pad_1d(xp, radius, dim=0)
    xp = xp.unsqueeze(0).unsqueeze(0)      # (1, 1, H+2r, W+2r), the shape conv2d wants
    x_h = F.conv2d(xp, kernel.view(1, 1, 1, -1))
    x_v = F.conv2d(x_h, kernel.view(1, 1, -1, 1))
    return x_v.squeeze(0).squeeze(0)


def _masked_blur(y, valid, sigma):
    """Gaussian blur of `y` that averages only the `valid` pixels.

    About 0 where no valid pixel is in reach."""
    valid_f = valid.to(_BLUR_DTYPE)
    num = _gaussian_blur_2d(y.to(_BLUR_DTYPE) * valid_f, sigma)
    den = _gaussian_blur_2d(valid_f, sigma)          # how much of the neighborhood is valid
    den_safe = torch.where(den > 1e-6, den, torch.ones_like(den))
    return (num / den_safe).to(y.dtype)


def _group_weights(bad_frac, valid, sigma, frac_max):
    """0 where overburned samples spoil this exposure time for the pixel, 1 elsewhere.

    Spoiled = the pixel is overburned in every frame, or more than `frac_max` of the samples
    around it are overburned."""
    bad_nearby = _gaussian_blur_2d(bad_frac.to(_BLUR_DTYPE), sigma).to(torch.float64)
    return (valid & (bad_nearby <= frac_max)).to(torch.float64)


def _group_average(raw_frames, t, dark_bias, dark_rate, overburn_hi, device):
    """Per-pixel average of the frames of one exposure time `t`, dark signal subtracted.

    Overburned samples are left out. Returns
      avg:      the average, 0 where every frame was overburned
      valid:    False where every frame was overburned
      bad_frac: fraction of the frames overburned at that pixel"""
    sum_x = torch.zeros(raw_frames[0].shape, dtype=torch.float64, device=device)
    n_good = torch.zeros_like(sum_x)
    for raw in raw_frames:
        x = torch.as_tensor(np.asarray(raw, dtype=np.float64), device=device)
        overburned = x >= overburn_hi                # judged before the dark is subtracted
        good = (~overburned).to(torch.float64)
        if dark_bias is not None:
            x = x - (dark_bias + dark_rate * float(t))
        assert torch.isfinite(x).all(), f"NaN/inf in a {t} s flat or in the dark model"
        sum_x += good * x
        n_good += good

    valid = n_good > 0
    avg = torch.where(valid, sum_x / n_good.clamp(min=1), 0.0)
    bad_frac = 1.0 - n_good / len(raw_frames)
    return avg, valid, bad_frac


@dataclass
class FlatModel:
    """The fitted per-pixel correction. Call `apply_masked` to correct a light."""

    a: np.ndarray              # (H, W) float32, corr = a + b*blurred + c*blurred**2
    b: np.ndarray              # (H, W) float32
    c: np.ndarray              # (H, W) float32
    reliable: np.ndarray       # (H, W) bool, False = could not be fitted, a = b = c = 0
    exposures: np.ndarray      # (n_exposures,) float64, distinct exposure times of the flats
    n_frames: int
    value_threshold: float     # FLAT_MODEL_VALUE_THRESHOLD used for the fit
    frame_report: list         # one dict per exposure time, for print_report

    def evaluate(self, blurred):
        """The fitted `corr`, clamped."""
        blurred = np.asarray(blurred, dtype=np.float64)
        corr = self.a + self.b * blurred + self.c * blurred ** 2
        return np.clip(corr, -FLAT_CORR_CLAMP, FLAT_CORR_CLAMP)

    def evaluate_refined(self, value):
        """The `corr` for a light's pixels.

        `evaluate` needs `blurred`, but a light has only the measured `value`. So the first
        pass estimates `blurred` and the second pass uses the estimate."""
        blurred_estimate = value + self.evaluate(value)
        return self.evaluate(blurred_estimate)

    def _fade(self, value):
        """1 = full correction, 0 = none; a smooth cosine step just below the threshold."""
        lo = FLAT_FADE_START_FRAC * self.value_threshold
        hi = self.value_threshold
        v = np.asarray(value, dtype=np.float64)
        u = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * u))

    def apply_masked(self, value):
        """Correct a light: takes its dark-subtracted (H, W) pixels, returns corrected ones.

        Pixels at/above `value_threshold` are returned unchanged."""
        corrected = value + self.evaluate_refined(value)
        w = self._fade(value)
        return w * corrected + (1.0 - w) * value


def fit_flat_model_from_stack(times, frames, dark_model=None):
    """The fit described at the top of this file. Returns a FlatModel.

    `times`: exposure time of each frame. `frames`: decoded (H, W) arrays, one brightness per
    pixel (mean of R, G, B), dark not subtracted yet; all are held in memory at once.
    `dark_model`: a DarkModel, or None to skip dark subtraction."""
    device = cuda_device()
    frames = list(frames)
    n = len(frames)
    assert len(times) == n, (len(times), n, "times and frames length mismatch")
    assert n >= MIN_FLAT_FRAMES, f"need >= {MIN_FLAT_FRAMES} flat frames, got {n}"

    dark_bias = dark_rate = None
    if dark_model is not None:
        dark_bias = torch.as_tensor(dark_model.bias, dtype=torch.float64, device=device)
        dark_rate = torch.as_tensor(dark_model.rate, dtype=torch.float64, device=device)

    groups = {}     # exposure time -> its frames
    for t, frame in zip(np.round(np.asarray(times, dtype=np.float64), 9), frames):
        groups.setdefault(float(t), []).append(frame)

    # Least squares, separately for each pixel, from sums over the exposure times:
    #   S[k] = sum of w * blurred**k,   T[k] = sum of w * blurred**k * corr
    S = [torch.zeros(frames[0].shape, dtype=torch.float64, device=device) for _ in range(5)]
    T = [torch.zeros_like(S[0]) for _ in range(3)]
    frame_report = []

    for t in sorted(groups):
        avg, valid, bad_frac = _group_average(
            groups[t], t, dark_bias, dark_rate, OVERBURN_HI, device)
        blurred = _masked_blur(avg, valid, FLAT_HIGHPASS_SIGMA_PX)
        corr = blurred - avg

        # w = 1 where the pixel uses this exposure time, 0 where it doesn't. The brightness
        # test alone is not enough: where everything within the blur's reach (4 sigmas) is
        # overburned, pixel values are set to 0, `blurred` is ~0 and passes.
        w = _group_weights(bad_frac, valid, FLAT_HIGHPASS_SIGMA_PX,
                           NEIGHBORHOOD_OVERBURN_FRAC_MAX)
        w = w * (blurred < FLAT_MODEL_VALUE_THRESHOLD)

        term = w
        for k in range(5):
            S[k] += term
            if k < 3:
                T[k] += term * corr
            term = term * blurred

        frame_report.append({
            "t": t,
            "n_frames": len(groups[t]),
            "mean_weight": float(w.mean().item()),   # fraction of pixels that used this t
        })

    # The equations to solve are M @ (a, b, c) = V, where M[i][j] = S[i + j] and V = T.
    M = torch.stack([S[i + j] for i in range(3) for j in range(3)], dim=-1)
    M = M.reshape(*S[0].shape, 3, 3)
    V = torch.stack(T, dim=-1)

    # The determinant is ~0 when a pixel has fewer than 3 points, or when their `blurred`
    # values are too close together (3 evenly spaced ones must be at least ~0.008 apart).
    # Such pixels can't be solved: give the solver a dummy matrix, then set a = b = c = 0.
    reliable = torch.linalg.det(M).abs() > 1e-12
    dummy = torch.eye(3, dtype=torch.float64, device=device)
    M = torch.where(reliable[..., None, None], M, dummy)
    abc = torch.linalg.solve(M, V[..., None])[..., 0]
    abc = torch.where(reliable[..., None], abc, 0.0)
    assert torch.isfinite(abc).all(), "the flat fit produced NaN/inf"

    a, b, c = (x.cpu().numpy() for x in abc.to(torch.float32).unbind(dim=-1))
    return FlatModel(
        a=a, b=b, c=c, reliable=reliable.cpu().numpy(),
        exposures=np.asarray(sorted(groups), dtype=np.float64), n_frames=n,
        value_threshold=FLAT_MODEL_VALUE_THRESHOLD, frame_report=frame_report,
    )


def fit_flat_model(flat_dir, dark_model):
    """Decode every flat NEF in `flat_dir` and fit the model."""
    files = enumerate_frames(Path(flat_dir))
    assert files, f"no flat NEFs found in {flat_dir}"

    times = [get_info_from_exif(f)[0] for f in files]
    frames = (dark_model.repair(decode_nef_linear(f))
              for f in tqdm.tqdm(files, desc="flat decode"))
    return fit_flat_model_from_stack(times, frames, dark_model=dark_model)


def print_report(model):
    print(f"flatcal: fit from {model.n_frames} flat frame(s) across "
          f"{len(model.exposures)} distinct exposure time(s) "
          f"({model.exposures.min():.6f} .. {model.exposures.max():.6f} s)")

    print(f"{'exposure (s)':>14} {'frames':>7} {'mean weight':>13}")
    for r in sorted(model.frame_report, key=lambda r: r["t"]):
        print(f"{r['t']:>14.6f} {r['n_frames']:>7d} {r['mean_weight']:>13.3%}")

    frac_reliable = float(model.reliable.mean())
    print(f"flatcal: {frac_reliable:.3%} of pixels have a reliable fit (nonsingular 3x3 solve, "
          f">=3 exposure groups with distinct blurred values below value_threshold); the rest "
          f"fall back to no correction (a=b=c=0)")
    print(f"flatcal: value_threshold = {model.value_threshold:.5f} -- data at/above this never "
          f"entered the fit; apply_masked fades the correction out over "
          f"[{FLAT_FADE_START_FRAC * model.value_threshold:.5f}, "
          f"{model.value_threshold:.5f}] and never applies it at/above the threshold itself, "
          f"regardless of `reliable`")

    a, b, c = model.a, model.b, model.c
    print(f"flatcal: intercept  (a) mean {a.mean():+.5f}, min {a.min():+.5f}, max {a.max():+.5f}")
    print(f"flatcal: linear     (b) mean {b.mean():+.5f}, min {b.min():+.5f}, max {b.max():+.5f}")
    print(f"flatcal: quadratic  (c) mean {c.mean():+.5f}, min {c.min():+.5f}, max {c.max():+.5f}")

    # How many pixels hit the clamp, at both ends of the brightness range the model covers.
    for v, label in ((0.0, "dim"), (0.999 * model.value_threshold, "near threshold")):
        corr = model.evaluate_refined(np.full_like(a, v, dtype=np.float64))
        n_lo = int(np.sum(corr <= -FLAT_CORR_CLAMP + 1e-6))
        n_hi = int(np.sum(corr >= FLAT_CORR_CLAMP - 1e-6))
        print(f"flatcal: at value={v:.5f} ({label}): "
              f"{n_lo:,} pixel(s) clamped low, {n_hi:,} clamped high "
              f"({(n_lo + n_hi) / corr.size:.3%})")
