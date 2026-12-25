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

**Where it stands:** piece 1 + 2 landed — ingestion (scan `lights/`: EXIF + sensor
brightness, exposure groups) **and** the dark-current model (fit bias + rate from
`darks/`), printed by `python vA/pipeline.py`. The flat-field fit (fit `corr = a + b*blurred +
c*blurred**2` per pixel from `flats/`, grouped by exposure time) is in progress. No moon
detection, stacking or outputs yet.

**What v9 does, in brief (the target behavior):** decode NEF raws, calibrate + dark/flat
correct, register cross-exposure, merge on one physical brightness scale with the moon
blanked, normalize and sharpen the composite, and save RGB/display outputs — all
self-contained under `vA/` with no cross-version dependencies.
