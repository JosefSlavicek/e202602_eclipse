"""Per-frame overburn mask + merge weight, measured once from the unmodified raw.

We compute these at ingestion -- before dark subtraction, before flat-field correction,
before anything else touches the frame -- straight from the decoded raw counts.
Saturation is a property of the sensor's raw reading, so deciding it here means a later
correction can't nudge a pixel across the threshold.

Two products per light frame, cached to disk and never recomputed downstream:

  overburn  (H, W) bool   -- ANY color channel >= RAW_OVERBURN_HI, dilated by
                            OVERBURN_DILATE_PX. The only hard exclusion: a saturated
                            pixel's true value is lost, so we drop it from the
                            within-exposure average outright, not just down-weight it.
                            Per channel, not on the gray mean: in the corona G is ~1.6x R
                            and ~3-4x B, so G clips while the gray mean is only ~0.63 --
                            a gray threshold let gray 0.63..0.99 (silently compressed by
                            the clipped G) into the merge with full weight. The dilation
                            covers demosaic spreading a clipped G photosite into its
                            neighbours' interpolated values.
  weight    (H, W) float  -- a continuous window over the BRIGHTEST channel (see
                            `window`): full trust in the middle of the range, tapering
                            to a small floor near 0 and RAW_OVERBURN_HI. This is the
                            merge weight -- not anything derived from calibrated
                            brightness -- and it rides through every warp alongside the
                            image data (see merge.average_exposure_radiance).

`run` saves (decoded, overburn, weight) per frame so the raw is decoded exactly once;
`apply_corrections` reads that cached decode back and bakes in dark/flat correction, so
the NEF is never decoded a second time.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import tqdm

from eclipse_v9.inputs import _decode_nef_linear

RAW_OVERBURN_HI = 0.99       # decoded raw fraction at/above which a channel is saturated
OVERBURN_DILATE_PX = 2       # grow the overburn mask by this much (demosaic spreading)
MEASURE_VERSION = 2          # bump when overburn/weight change; stale cache entries are redone
WINDOW_LO = 0.0
WINDOW_PLATEAU = 0.5         # fraction of [lo, hi] held at full weight; the outer quarters
                              # taper smoothly (Tukey-style) instead of a hard cutoff
WINDOW_EPS = 1.0e-4          # weight floor added to every window() output so it is never
                              # exactly 0 at/beyond lo or hi, only ever small


def window(x: np.ndarray, lo: float, hi: float, plateau: float = WINDOW_PLATEAU) -> np.ndarray:
    """Continuous weight over [lo, hi]: 1.0 on the middle `plateau` fraction, cosine taper
    down to (but never below) `WINDOW_EPS` at lo/hi and beyond. Plain numpy — this runs once
    per raw frame on the CPU decode, never on the GPU.
    """
    edge = (1.0 - plateau) / 2.0
    u = (x - lo) / (hi - lo)
    ramp = 0.5 * (1.0 - np.cos(math.pi * np.clip(u / edge, 0.0, 1.0)))
    fall = 0.5 * (1.0 - np.cos(math.pi * np.clip((1.0 - u) / edge, 0.0, 1.0)))
    w = np.minimum(ramp, fall)
    return np.where((u > 0.0) & (u < 1.0), w, 0.0) + WINDOW_EPS


def _decode_nef_rgb16(path: Path) -> np.ndarray:
    """(H, W, 3) uint16 -- the exact postprocess `inputs._decode_nef_linear` uses, before
    it averages the channels."""
    import rawpy
    with rawpy.imread(str(path)) as raw:
        return raw.postprocess(
            gamma=(1, 1), no_auto_bright=True, output_bps=16,
            user_wb=[1.0, 1.0, 1.0, 1.0], user_flip=0,
        )


def decode_and_measure(path: Path):
    """(decoded, overburn, weight) for one light NEF, straight off the unmodified raw.

    `decoded` is bit-identical to `inputs._decode_nef_linear` (same postprocess, same
    float32 channel mean / 65535); only overburn and weight look at the channels.
    """
    from scipy.ndimage import binary_dilation
    rgb = _decode_nef_rgb16(path)
    decoded = rgb.astype(np.float32).mean(axis=2) / 65535.0
    brightest = rgb.max(axis=2).astype(np.float32) / 65535.0
    overburn = brightest >= RAW_OVERBURN_HI
    if OVERBURN_DILATE_PX > 0:
        k = 2 * OVERBURN_DILATE_PX + 1
        overburn = binary_dilation(overburn, structure=np.ones((k, k), dtype=bool))
    weight = window(brightest, WINDOW_LO, RAW_OVERBURN_HI).astype(np.float32)
    return decoded, overburn, weight


def _cached_ok(cache_dir: Path, ii) -> bool:
    path = _cache_path(cache_dir, ii)
    if not path.is_file():
        return False
    with np.load(path) as z:
        return "measure_version" in z.files and int(z["measure_version"]) == MEASURE_VERSION


def _cache_path(cache_dir: Path, ii) -> Path:
    return Path(cache_dir) / f"{ii.path.stem}.npz"


def _corrected_path(corrected_dir: Path, ii) -> Path:
    return Path(corrected_dir) / f"{ii.path.stem}.npy"


def run(light_infos, cache_dir: Path) -> None:
    """Decode + measure every light frame not already cached. Idempotent."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [ii for ii in light_infos if not _cached_ok(cache_dir, ii)]
    print(f"rawprep: {len(light_infos) - len(todo)} frame(s) already cached "
          f"(measure v{MEASURE_VERSION}), {len(todo)} to decode")
    for ii in tqdm.tqdm(todo, desc="rawprep decode"):
        decoded, overburn, weight = decode_and_measure(ii.path)
        np.savez(
            _cache_path(cache_dir, ii),
            decoded=decoded.astype(np.float32), overburn=overburn, weight=weight,
            measure_version=np.int64(MEASURE_VERSION),
        )


def apply_corrections(light_infos, cache_dir: Path, corrected_dir: Path, *,
                       dark_model=None, flat_model=None) -> None:
    """Bake dark/flat correction into each cached raw decode, save the corrected array.

    Skips frames already corrected, so resuming a run does not re-touch every file. Reads
    `decoded` back from the rawprep cache (never re-decodes the NEF).
    """
    corrected_dir = Path(corrected_dir)
    corrected_dir.mkdir(parents=True, exist_ok=True)
    todo = [ii for ii in light_infos if not _corrected_path(corrected_dir, ii).is_file()]
    print(f"rawprep: {len(light_infos) - len(todo)} frame(s) already corrected, "
          f"{len(todo)} to process"
          + (" (dark)" if dark_model is not None else "")
          + (" (flat)" if flat_model is not None else ""))
    for ii in tqdm.tqdm(todo, desc="rawprep correct"):
        with np.load(_cache_path(cache_dir, ii)) as z:
            corrected = z["decoded"].astype(np.float64)
        if dark_model is not None:
            corrected = corrected - (
                dark_model.bias.astype(np.float64)
                + dark_model.rate.astype(np.float64) * float(ii.exposure_time)
            )
        if flat_model is not None:
            corrected = flat_model.apply_masked(corrected)
        np.save(_corrected_path(corrected_dir, ii), corrected.astype(np.float32))


def load_measurements(cache_dir: Path, ii):
    """(overburn, weight) numpy arrays for one frame, from the rawprep cache."""
    with np.load(_cache_path(cache_dir, ii)) as z:
        return z["overburn"], z["weight"]


def load_corrected(corrected_dir: Path, ii) -> np.ndarray:
    """The dark/flat-corrected decoded array for one frame."""
    return np.load(_corrected_path(corrected_dir, ii))
