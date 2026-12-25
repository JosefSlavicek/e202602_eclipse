# v9 — bracketed exposures on one physical brightness scale

v9 is a self-contained copy of v8: same `vN/eclipse_vN/` convention v3 established, no
cross-version imports, all imports/paths/outputs under `v9/`/`eclipse_v9/` so it runs and
fails on its own. v9 is meant to live independently of v8 — v8 has since been deleted and v9 does not depend on it. The provenance below still describes v8's history (which v9 inherits unchanged).

v8 is a self-contained copy of v7 (no cross-version imports), pared down to exactly one
configuration: `pipeline.py` now takes only `--nef-dir`, `--workdir`,
`--exposure-group-subsample` and `--start-stage`; every other former flag (merge mode,
dark/flat model on/off, registration refinement, RNG seed, ...) is hardcoded at what was
v7's default, and the code paths those flags used to switch away from (v2's legacy
per-pair-exponent merge chain, the standalone test/debug/sweep scripts, the notebook, the
Jupyter display helpers) are deleted outright rather than left unreachable. The produced
composite is unchanged from v7's default run; only the surface is narrower. Runs are also
now seeded (see `eclipse_v9/device.py`'s `seed_everything`) — reruns on the same
machine/GPU/driver are bitwise reproducible.

v7 itself started as a self-contained copy of v6 and diverged in two ways, both still true
here:

- **NEF-only.** The JPG/atmosphere/inject input modes are gone; there is one source class
  (`NefSource`) and one input contract.
- **Merge weight moved to ingestion.** Previously the cross-exposure merge weight
  (`merge._window`) was derived *after* dark/flat/calibration, from each exposure group's
  averaged, calibrated radiance — clamped to `[0, 1/t_eff]` just to give the window a domain
  to operate on. Now `rawprep.py` measures overburn and the merge weight **once per raw
  frame, at ingestion**, directly off the unmodified decode, before dark/flat correction
  ever runs. Those per-frame maps ride through the same warps the image data goes through
  (intra-exposure pose in `merge.average_exposure_radiance`, then the cross-exposure chain
  in `merge.merge_to_composite`), landing pixel-aligned with the data they weight — and
  since the weight is never in radiance units, it needs no `[0, 1/t_eff]` clamp at all.

The rest of this README describes v6's history relative to v5 and v2, which still applies to
v9's calibration/registration machinery (unchanged) even though the input layer and merge
weighting described above have moved on.

v5 is a self-contained copy of v2 with the radiometry replaced as specified in
`../PHOTOMETRY_SPEC.md`.

**What changed.** v2 fitted a separate exponent to each adjacent pair of exposures,
multiplied those 16 exponents down a ladder to put everything on one scale, and combined
with a hand-shaped bell weight. That is unsound: the exponents came out spread 0.87–1.39
when a single camera response demands they be equal, each fit silently absorbed whatever
else differed between its two frames, the errors compound along the chain, and the weight
was chosen by eye. v5 recovers the camera's response curve **once** for the whole bracket —
together with corrections to the shutter times, which the camera reports inaccurately —
converts every frame to physical brightness independently, and combines with weights derived
from each measurement's actual uncertainty.

Stages 0 and 1 are unchanged except that stage 1 now does **two** passes per exposure: first
fits the legacy (min-shift-pair) starting point, then selects the anchor frame (the frame
with the lowest mean pairwise registration residual) and re-fits with that frame pinned at
exactly (0, 0, 0). Stage 2 is rewritten around that anchor: there is no per-pair brightness
exponent at all.

**Stage 2 — linear-in-time cross-exposure registration.** From the stage-1 pairwise
registrations it estimates the sky's own motion — translation velocity and rotation rate —
per exposure group (pairs with |dt| > 5 s), drops the ~50% of groups with the highest std on
each quantity (translation and rotation separately; dropped groups still contribute frames to
the merge and the calibration), averages the surviving pairs weighted by |dt|, and builds a
single direct rigid transform per exposure: shift = v·(t_ref − t_anchor), rotation = −r·(t_ref
− t_anchor), where t_ref and t_anchor are the anchor-frame timestamps of the reference
exposure and this exposure. No re-registration happens after calibration: the calibration
re-uses that same chain, and nothing re-fits the alignment on physical radiance.

## Layout

| file | what it does |
|---|---|
| `eclipse_v9/stage2.py` | builds the direct cross-exposure chain: per-exposure sky-motion stats (velocity + rotation rate, |dt| > 5 s), worst-50% group filter (per quantity), |dt|-weighted average, single rigid transform per exposure |
| `eclipse_v9/calib.py` | recovers `ln f` at 64 knots + per-exposure shutter corrections (Debevec–Malik, sparse `lsqr`, corrections by alternation) |
| `eclipse_v9/rawprep.py` | measures per-frame overburn mask + merge weight once, straight off the unmodified raw decode, before dark/flat correction; also bakes dark/flat correction into a cached "corrected" array once fit, so the NEF is decoded exactly once |
| `eclipse_v9/merge.py` | per-frame brightness, inverse-variance merge, common moon blanking, `NO_DATA` sentinel; weight comes from `rawprep`'s per-frame maps, warped alongside the data (not derived from calibrated radiance); also keeps every exposure's own weight map (before summing) and writes it as `v9-stage3_weights.npy` — large by design, see below |
| `eclipse_v9/warp.py` | reference-grid warping and the direct cross-exposure chain, shared by the calibration and the merge |
| `eclipse_v9/inputs.py` | `NefSource`: finds `lights/`/`darks/`/`flats/` under the folder it's given; `load_gray` reads the rawprep-corrected cache (`set_cache_dirs`), `load_overburn`/`load_weight` read the raw-measured cache, `load_radiance` divides by the effective exposure (shutter-corrected via `set_calibration`) |
| `eclipse_v9/darkcal.py` | per-pixel dark-current model `bias + rate * t`, fit by OLS over every `darks/` frame at once against the plain EXIF-reported `t` — deliberately no shutter-time correction (see its module docstring for why matched-by-label subtraction doesn't need one); writes `v9-dark.pkl` |
| `eclipse_v9/flatcal.py` | per-pixel flat field, **high-frequency only and brightness-dependent**: `flats/` is grouped by exposure time (dropping frames with too many saturated pixels and whole groups with too few survivors), each group gets the usual high-pass treatment (sigma=24px Gaussian blur, mirror-padded, subtracted from each dark-subtracted frame first), then every pixel gets its own least-squares line `a(x,y) + b(x,y)*value` fit across groups (falling back to a single brightness-independent map if fewer than 2 groups qualify); `FlatModel.evaluate(value)` clamps the result to `[0.95, 1.05]` at apply time; writes `v9-flat.pkl` |
| `eclipse_v9/stage3.py` | display chain, unchanged, plus the merge→display handoff and `DISPLAY_GAMMA` |
| `pipeline.py` | the runner: **raw prep** → **dark model** → **flat model** → **apply dark/flat** → stage0 → 1 → 2 → calibration → 3 |

## Running

```bash
source /home/slavik/usr/anaconda3/etc/profile.d/conda.sh && conda activate e202602_eclipse
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2

python v9/pipeline.py                                    # full run
python v9/pipeline.py --nef-dir /path/to/raws            # lights/darks/flats live under this dir
python v9/pipeline.py --workdir /path/to/run              # default /home/slavik/tmp/eclipse_v9_run
python v9/pipeline.py --exposure-group-subsample 2        # ~half the exposure groups, faster iteration
python v9/pipeline.py --start-stage 3                     # resume from stage 1/2 pickles (calibration)
python v9/pipeline.py --start-stage 4 --radial-mode legacy # stage 3 with the old display normalization
```

Everything else (merge mode, dark/flat model on/off, registration refinement, RNG seed) is
fixed in code at what was v7's default (inherited by v8 unchanged, hence by v9) — see the top of this README.

## Per-exposure weight stack

`v9-stage3_weights.npy` — shape `(n_exp, H_crop, W_crop)` float32, one full-resolution
weight map per exposure in the merge's cross-exposure chain, cropped identically to
`v9-stage3_composite.npy`. `v9-stage3_weights.npy[k]` is exactly the weight exposure
`v9-stage3_weights_exposures.npy[k]` (that array's reported shutter time, seconds)
contributed to `composite_variance` at every pixel, *before* summing across exposures —
`v9-stage3_weights.npy.sum(axis=0) == 1 / v9-stage3_variance.npy` at every covered pixel.
Large on purpose (~100MB per exposure, tens of exposures): it exists to let you look at
which exposure dominates a given pixel, not to be loaded casually. `argmax(axis=0)` against
`v9-stage3_weights_exposures.npy` gives the dominant exposure per pixel cheaply, if that is
all you need.

## What to look at in the output

| number | expected on the real JPEG data |
|---|---|
| `lsqr istop` | 2 (**3 means ill-conditioned and the answer is wrong**) |
| monotonicity violations | 0 |
| residual, core `v ∈ [0.25, 0.85]` | ~0.73 % rms, no bias |
| per-exposure corrections | 0.93–1.10, none pinned at the ±25 % clamp, largest on the shortest exposures |
| response local exponent | ~1.82 at `v=0.20` rising to ~3.82 at `v=0.80` (a power law would be constant) |
| re-registration movement | median ~0.36 px, max ~0.72 px over 14 pairs (all multiples of the 0.18 px search cell) |
| `max \|change in ln c\|` after recalibration | small — if it is not, one alternation step was not enough |
| coverage gaps outside the moon | 0 % |
| brightness spread p99/p50 | ~233 (v2's composite, which the display chain is tuned for, was 167) |

If the corrections come out at the clamp, or `istop == 3`, the alternation has been turned
into a joint solve — see `PHOTOMETRY_SPEC.md` §3.5 trap 1.

## Deliberate approximations

- The calibration is fitted on per-exposure averages of **encoded** values while the merge
  averages brightness. Wrong order in principle; the frames within a group are registered
  copies of the same scene, so the spread is noise-level and the bias second order. The curve
  is unknown when those averages are built, which is why.
- Registration and calibration are mutually dependent — the calibration needs corresponding
  pixels, the registration now needs the response curve — and the pipeline runs **one**
  alternation step, not a loop to convergence. The recalibration prints how far the shutter
  corrections moved; if that is not small, add a second step rather than assuming one sufficed.
- The refined registration masks the target with the longer exposure's coverage **un-warped**.
  The pair is within tens of pixels of alignment before the search starts and the mask edge
  sits in the saturated core, so the error is confined to where nothing is being matched.
- Pairs outside the calibrated exposure set (the two shortest) keep their stage-2 transform.
  Nothing downstream reads them; the merge starts at the third-shortest.
- One response curve for the **mean of R, G, B**. The three channels have different curves
  and different clipping points; per-channel calibration is strictly better and is the
  natural next step.
- The two shortest exposures are dropped (inherited from v2, no recorded reason; kept for
  comparability).
- `GAIN_E_PER_UNIT` and `READ_SIGMA` in `inputs.py` are placeholders setting only relative
  weighting between raw frames. Measure them from a flat-field pair: variance against mean is
  a straight line, slope `1/gain`, intercept `read_noise²`.
