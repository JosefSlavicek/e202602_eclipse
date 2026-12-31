# vA — clean-room rebuild of the eclipse pipeline

**Intent (this is what vA is):**

- Do the same job the v9 pipeline does — NEF-only solar eclipse stacking into one
  composite image on a physical brightness scale.
- Be **cleaned and simplified as far as possible**:
  - remove anything unused,
  - strip every option, flag and mode beyond the default behavior,
  - no configuration surface to tune away from — just the code and sensible defaults.
- Be **maximally human-readable**, with short human-friendly comments, not too much.
  Prefer plain, simple phrasing over clever or compressed ones.
- Imports live at the top of the file; no function-local imports.
- Built **gradually** — stage by stage, checked against v9's behavior — not as a one-shot
  refactored copy of v9.
- **Every line of vA will be revised and signed off by the human** before it lands.
- In the past, on an older algorithm, we did the same kind of thing — the same four-stage
  pipeline. It lives at
  `/home/slavik/e202602_eclipse/kaggle_datasets/e202602_eclipse_src/v1` (not in the repo); its
  master notebook
  (`/home/slavik/e202602_eclipse/kaggle_datasets/e202602_eclipse_src/v1/pipeline.ipynb`)
  walks the algorithm step by step and is the closest on-disk example of the plain,
  human-readable comment style vA wants.

**Where it stands:** `python vA/pipeline.py` scans `lights/` (EXIF, brightness, exposure
groups), fits the dark-current model from `darks/` and the flat-field model from `flats/`,
saves every light corrected, with its overburn mask and merge weight, finds the moon in each,
aligns all lights by their corona, measures how bright each light is compared with the others,
measures the moon's edge exactly, and merges the lights into one image, saved as `merged.npy`:
brightness per second. Then it evens out the brightness, so that the whole corona is visible, and
saves that as `gray.png`. Then it sharpens the fine structures: `sharpened.png`. Last, it merges
the lights once more in color, and saves the finished pictures: `daylight.png`, and
`dusk_glow_soft.png`, `dusk_glow_medium.png` and `dusk_glow_strong.png`.

`pipeline.ipynb` does the same step by step, with explanations and pictures.

**What v9 does, in brief (the target behavior):** decode NEF raws, calibrate + dark/flat
correct, register cross-exposure, merge on one physical brightness scale with the moon
blanked, normalize and sharpen the composite, and save RGB/display outputs — all
self-contained under `vA/` with no cross-version dependencies.
