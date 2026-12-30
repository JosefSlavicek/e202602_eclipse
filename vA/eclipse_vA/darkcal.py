"""Dark-current model: per-pixel bias + rate fit, from the darks/ folder.

The darks bracket is shot at the same exposure times as the lights, several frames each.
Rather than average each exposure time's darks on its own, we fit one line per pixel,
`dark(t) = bias + rate * t`, using every dark frame at once. Pooling gives a much lower-noise
estimate than any single exposure time's few frames.

No shutter correction is fitted here, on purpose. We always subtract `bias + rate * t` from a
frame reporting that same `t`, so whatever the reported time's error is, it's the same error
on the dark and the light frame, and it cancels out of the subtraction.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tqdm

from eclipse_vA.inputs import enumerate_frames, decode_nef_linear, get_info_from_exif

MIN_DARK_FRAMES = 3


@dataclass
class DarkModel:
    """Everything the correction step needs. Plain numpy, picklable."""

    bias: np.ndarray          # (H, W) or (H, W, 3) float32, signal at t = 0
    rate: np.ndarray          # the same shape, signal per second
    exposures: np.ndarray     # (n_exposures,) distinct reported exposure times used
    n_frames: int
    residual_rms: float       # rms of (measured - bias - rate*t) over all fitted frames


def fit_dark_model_from_stack(times, frames):
    """OLS `bias + rate * t` per pixel, streamed implementation to save memory.

    `times`: reported exposure times, one per frame. `frames`: iterable of arrays, all of
    the same shape: (H, W), or (H, W, 3) for colors.
    """
    times = np.asarray(times, dtype=np.float64)
    n = times.shape[0]
    assert n >= MIN_DARK_FRAMES, f"need >= {MIN_DARK_FRAMES} dark frames, got {n}"
    assert len(set(np.round(times, 12))) >= 2, (
        "all dark frames have the same exposure time; rate is not identifiable")

    S0 = float(n)
    S1 = float(times.sum())
    S2 = float((times ** 2).sum())
    det = S0 * S2 - S1 * S1
    assert abs(det) > 1e-12, "exposure times are degenerate for a linear fit"

    Sy = Sty = Syy = None
    seen = 0
    for t, frame in zip(times, frames):
        y = np.asarray(frame, dtype=np.float64)
        if Sy is None:
            Sy = np.zeros_like(y)
            Sty = np.zeros_like(y)
            Syy = np.zeros_like(y)
        Sy += y
        Sty += t * y
        Syy += y * y
        seen += 1
    assert seen == n, (seen, n, "times and frames length mismatch")

    bias = (S2 * Sy - S1 * Sty) / det
    rate = (S0 * Sty - S1 * Sy) / det
    sse = np.maximum(Syy - bias * Sy - rate * Sty, 0.0)   # >= 0 up to float error
    dof = max(n - 2, 1)
    rms = float(np.sqrt(np.mean(sse / dof)))

    return bias.astype(np.float32), rate.astype(np.float32), rms


def fit_dark_model(dark_dir, decode=decode_nef_linear):
    """Decode every dark NEF in `dark_dir` and fit the per-pixel bias/rate model.

    `decode` turns the path of a NEF into an array. The model gets the shape of this array."""
    files = enumerate_frames(Path(dark_dir))
    assert files, f"no dark NEFs found in {dark_dir}"

    times = np.asarray(
        [float(get_info_from_exif(f)[0]) for f in files], dtype=np.float64)

    def _decoded_frames():
        for f in tqdm.tqdm(files, desc="dark decode"):
            yield decode(f)

    bias, rate, rms = fit_dark_model_from_stack(times, _decoded_frames())
    exposures = np.asarray(sorted(set(np.round(times, 9))), dtype=np.float64)
    return DarkModel(
        bias=bias, rate=rate, exposures=exposures, n_frames=len(files), residual_rms=rms,
    )


def print_report(model):
    print(f"darkcal: fit from {model.n_frames} frames across {len(model.exposures)} "
          f"reported exposure times ({model.exposures.min():.6f} .. "
          f"{model.exposures.max():.6f} s)")
    print(f"darkcal: bias  mean {model.bias.mean():.5f}, p99 {np.percentile(model.bias, 99):.5f} "
          f"(decoded [0,1] units)")
    print(f"darkcal: rate  mean {model.rate.mean():.6f}/s, "
          f"p99 {np.percentile(model.rate, 99):.6f}/s (decoded [0,1] units per second)")
    hot = model.rate > (model.rate.mean() + 10.0 * model.rate.std())
    print(f"darkcal: {int(hot.sum())} pixels ({hot.mean():.4%}) at >10 sigma dark-current "
          f"rate (hot pixels)")
    print(f"darkcal: residual rms {model.residual_rms:.6f} (decoded [0,1] units, unexplained "
          f"by the linear fit)")
