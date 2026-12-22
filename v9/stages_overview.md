# Eclipse image processing — stage-by-stage summary

Pipeline on the current `main` (which `enhance202612` is based on, at `a36e860`).
All of it lives in `src/e202602_eclipse/v9/`; `camera/` scripts are hardware/setup
tools, not part of the image pipeline.

## Pipeline (`v9/pipeline.py`)

### 1. Raw prep (`rawprep.py`)
Decodes every NEF exactly once, straight off the raw decode, before anything else
touches it:
- **Overburn mask**: pixels at/above 99% of the decoded range are marked saturated
  and dropped entirely from the within-exposure average.
- **Merge weight**: a continuous Tukey-style window (full weight in the middle 50%,
  cosine taper at the edges, never exactly 0) over the decoded value. Measured once,
  cached to disk, and rides through the same warps as the image data.

### 2. Dark model (`darkcal.py`)
Per-pixel dark-current model `bias + rate * t`, fit by ordinary least squares over
every frame in `darks/` at once (pooled across exposure times, so low-noise).
Deliberately *no* shutter-time correction — the same reported-time error is on both
the dark and the light frames, so it cancels in the subtraction.

### 3. Flat model (`flatcal.py`)
Per-pixel flat correction for dust shadows and pixel-to-pixel sensitivity (not optical
vignetting): `flats/` grouped by exposure time (saturated pixels in a group are
skipped), each group high-pass filtered (σ=64px Gaussian, mirror-padded), then each
pixel gets its own least-squares line `a + b*blurred (+ c*blurred²)` fit across groups.
Correction is additive, clamped to [0.95, 1.05] at apply time, and evaluated twice
(two-pass refinement) to avoid systematic under-correction.

### 4. Apply dark/flat (`rawprep.apply_corrections`)
Bakes the dark/flat corrections into a cached per-frame "corrected" array — the NEF is
decoded once, not twice.

### 5. Stage 0 — ingest & moon detection (`stage0.py`)
- Enumerate frames (`NefSource.scan()`), group by exposure time, optional group
  subsampling.
- **Moon detection**: fast approximate disk finder → refine via gradient/triplet
  circumcenter fit (`find_moon`), on GPU.
- **Prune** moon detections that disagree with a rolling reference (radius outliers).
- **Interpolate** missing moon positions via a linear fit of (i,j) vs timestamp; set
  per-frame position uncertainty.
- **Intra-exposure registration**: clean each frame (polar + FFT), register every
  ordered pair within each group (stage1 grid search + stage2 finetune; groups larger
  than the cap get a self-consistent subset chosen first).

### 6. Stage 1 — pose estimation (`stage1.py`)
- Prune outliers (brightness-outlier drop on big groups, then triplet-consistency
  pruning) and drop broken pairwise regs.
- **Per-exposure global poses, two passes**: pass 1 fits the legacy (min-shift-pair)
  starting point; the anchor frame is then selected (the frame with the lowest mean
  pairwise registration residual); pass 2 re-fits with the anchor pinned at exactly
  (0, 0, 0), so every group shares the same gauge: its anchor frame is identity.

### 7. Stage 2 — cross-exposure registration (`stage2.py`)
- **Sky-motion stats** per exposure group from the stage-1 pairwise regs (pairs with
  |dt| > 5 s): translation velocity `(vx, vy) = -reg_shift/dt` and rotation rate
  `r = reg_rot/dt`, in deg/s.
- **Filter**: drop the ~50% of groups with the highest std of each quantity (translation
  and rotation separately; dropped groups still contribute frames to the merge and the
  calibration).
- **Average** the surviving pairs, weighted by |dt| of the pair, to get the bracket-wide
  sky velocity `(vx, vy)` and rotation rate `r` (the "known" sky motion).
- **Direct chain**: one rigid transform per exposure — `shift = v * (t_ref - t_anchor)`,
  `rotation = -r * (t_ref - t_anchor)` where `t_ref`/`t_anchor` are the anchor-frame
  timestamps of the reference exposure and this exposure — with the anchor-frame gauge
  from stage 1. The two shortest exposures are dropped by calibration/merge (reference =
  third-shortest).

### 8. Calibration (`calib.py`) — the physics
Recovers **one** camera response curve (`ln f` at 64 knots, fitted on samples across
~15 exposures, sparse `lsqr`, Debevec–Malik-style) plus **per-exposure shutter-time
corrections** (camera reports times inaccurately). Crucially, curve and corrections
are fit in an alternation loop, because fitting both at once is ill-conditioned
(`istop=3` silently returns garbage). Note: the two shortest exposures are dropped here
(inherited from v2, reason never recorded); calibration uses the third-shortest as
reference. The same direct-chain transforms from stage 2 are used as the across-exposure
alignment — there is no re-registration after calibration.

### 9. Stage 3 — merge & display chain (`stage3.py`, `merge.py`, `warp.py`)
- **Merge** (`merge.py`): converts each exposure's frames to physical brightness
  independently, averages, warps onto the reference exposure, sums with inverse-variance
  weights (window × integration time), moon-blanks the union of all per-frame disks,
  writes `NO_DATA` sentinel for pixels no exposure could measure; saves per-exposure
  weight maps (`v9-stage3_weights.npy`) and variance.
  Near the moon (`--merge-mode`):
  - `per_frame` (default): the moon crosses ~20 px of corona during totality, so each frame is
    used wherever its *own* moon is not in the way. `align.py` first measures, per frame, the
    residual misalignment (from corona structure, moon masked), the moon track (limb re-fit +
    straight line in time), the brightness drift, and the darkening of the first px next to
    the limb. `NO_DATA` is then only what is hidden in all frames (not exactly a circle).
  - `common`: blank the union of all moon disks (the original behaviour).
- **Crop** to mutual coverage, save composite + variance + preview PNG.
- **Display normalization** (`radial_normalize_display`): refit + grow moon circle to
  cover the blanked region (capped at 16 px growth, else fail), then (`--radial-mode`):
  - `v2` (default, `radial_v2.py`): subtract a smooth sky/scattered-light glow model
    (ring floor × angular factor, ramped in from 1.2 R to 4 R); divide each 0.5-px ring of
    ln(I − glow) by its exact ring mean (as legacy, so no concentric bands); compress only
    the coarse (4°) angular contrast at hole/streamer boundaries with a sign-preserving
    ring integral (no "triangle", fine rays/plumes/loops keep full contrast); ratio-like
    display curve whose black point rises where the ring is background;
    finally the dark floor (1 % ring quantile) is remapped to decay monotonically with r,
    removing the 1.3–2.5 R bump left by the compression (median and brighter unchanged)
    → `ctx.display`. Prominences and chromosphere are detected and kept as a separate layer
    (`ctx.display_prom`, brightness compressed); the corona is continued smoothly behind them.
  - `legacy`: polar transform + inner-rows extrapolation, sliding-window polar mean tone
    map (0.5×mean→0.4, 2×mean→1.0, two window sizes), then p3-percentile stretch
    ([p3, 1] → [0, 1]) in polar space → `ctx.display`.

  Moon blanked in both.
- **Sharpen** (`fft_unsharp_and_save`): sliding 256px-patch FFT-smoothed unsharp mask
  at three σ (1/2/4) with weights (12 / 6.93 / 4.0), with inward-median polar-median
  filter — the "sharpens streamers" step from the README. The moon is first filled with a
  smooth continuation of the corona, also behind prominences (`moon_fill.py`: biharmonic, matches limb value and
  slope at every angle) and blanked again afterwards, so there is no limb step to sharpen.
  `Stage3Context.limb_mode="legacy"` keeps the black moon with energy-protected limb
  coefficients (leaves a bright 1-px ring).
- **Colour merge** (`color.py`, `merge_color`): decodes the frames again in camera RGB and merges
  them with the same poses, weights and masks; corrects atmospheric dispersion (red/blue displaced
  by ~0.4 px); saves `v9-stage3_color.npy` (linear camera RGB). Needs `--merge-mode per_frame`.
- **True colours** (`--color`, files `v9-stage3_color_<mode>.png`): sky light of one measured
  colour plus corona/prominences in their own colour, brightness from the sharpened grayscale.
  White reference: `corona` (inner corona white, low-sun reddening removed), `daylight` (as
  recorded, golden), `warm` (half-way), `butter` (daylight shifted to a lighter yellow),
  `gold` (daylight colours, near-black sky, broad brightness compressed so highlights keep detail),
  `dusk` (`gold` with a deep blue sky: hand-made per-channel curves, `color.TONE_CURVES`),
  `dusk_glow_soft` / `_medium` / `_strong` (`dusk` plus part of the true radial falloff, light
  bloom and a film-like shoulder, so that it looks like light: `color.add_glow`).
- **False colour + vignette** (`--color false`, `rgb_vignette_and_radial_pickle`): R = grayscale as-is,
  G = 0.16 + 0.84·gray, B = 0.30 + 0.70·gray, then a radial Gaussian vignette
  (per-channel strength 0.25/0.28/0.37), save `v9-stage3_rgb_rescaled.png`.

## Known weak spots (from the README's own list — the target of `enhance202612`)
- Grayscale result vs. the real color of the event.
- Heavy postprocessing: 1px white ring around the Moon, unnatural corona brightness
  variations, background brightness variations.
- The unsharp mask confuses the brightest inner corona, so the Moon limb gets
  extended.
- Atmosphere effects are not modeled.
- Display constants were tuned against v2's (JPEG-scaled) composite.

## Working tree (uncommitted, not part of the pipeline)
- `camera/astro_forecast.py` (modified): PLACES now Punkva (49.4920922, 16.7914208, 724),
  Sloup (49.4402772, 16.7608422, 556), BlanskoCO (49.3929336, 16.6886411, 520);
  elevation-aware.
- `camera/focus_speed_test.py` (new, untracked): ~342-line shoot → download → score
  focus-hunt speed test.
