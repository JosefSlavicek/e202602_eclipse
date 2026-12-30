#!/usr/bin/env python3
"""vA -- clean-room rebuild of the eclipse pipeline.

For now this finds the lights/ frames and prints the per-exposure-time groups, fits the
dark-current model from darks/ and the flat-field model from flats/, saves the corrected
lights, finds the moon in them, aligns them, measures how bright each is compared with the
others, measures the moon's edge exactly, merges the lights into one image, and turns that into
a gray image that shows the whole corona. Later stages layer on top.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _find_package_root() -> Path:
    cwd = Path(__file__).parent.resolve()
    if (cwd / "eclipse_vA").is_dir():
        return cwd
    raise RuntimeError("Could not find eclipse_vA package alongside this script.")


ROOT = _find_package_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eclipse_vA.inputs import (
    NefSource,
    get_image_infos,
    group_by_exposure,
    print_exposure_groups,
)
from eclipse_vA.brightness import measure_gains
from eclipse_vA.darkcal import fit_dark_model, print_report
from eclipse_vA.flatcal import fit_flat_model, print_report as print_flat_report
from eclipse_vA.gray import make_gray
from eclipse_vA.lightprep import prepare_lights
from eclipse_vA.merge import merge_lights
from eclipse_vA.moon import detect_moons
from eclipse_vA.moon_edge import measure_dimming, refine_moons
from eclipse_vA.register import register_lights

DEFAULT_NEF_DIR = Path("/home/slavik/e202602_eclipse/my_raws")
# Intermediate files, about 40 GB. Every run overwrites them.
WORKDIR = Path("/home/slavik/tmp/eclipse_vA_run")


def main():
    ap = argparse.ArgumentParser(description="vA eclipse pipeline")
    ap.add_argument(
        "--nef-dir", type=Path, default=DEFAULT_NEF_DIR,
        help="Folder holding lights/, darks/ and flats/ (default: %(default)s)",
    )
    args = ap.parse_args()

    source = NefSource(args.nef_dir)
    image_infos = get_image_infos(source)
    print(f"Found {len(image_infos)} frames in {source.nef_dir}")

    exposure_groups = group_by_exposure(image_infos)
    print(f"Exposure groups: {len(exposure_groups)}")
    print_exposure_groups(exposure_groups)

    dark_model = fit_dark_model(Path(args.nef_dir) / "darks")
    print_report(dark_model)

    flat_model = fit_flat_model(Path(args.nef_dir) / "flats", dark_model=dark_model)
    print_flat_report(flat_model)

    lights_dir = WORKDIR / "lights"
    prepare_lights(image_infos, lights_dir, dark_model, flat_model)
    print(f"Prepared lights saved in {lights_dir}")

    detect_moons(exposure_groups, lights_dir)
    register_lights(exposure_groups, lights_dir)
    measure_gains(exposure_groups, lights_dir)

    # Leave out the lights whose gain could not be measured: they have too few good pixels.
    image_infos = [ii for ii in image_infos if not np.isnan(ii.gain)]
    refine_moons(image_infos, lights_dir)
    edge_brightness_profile = measure_dimming(image_infos, lights_dir)
    merged = merge_lights(image_infos, lights_dir, edge_brightness_profile)
    np.save(WORKDIR / "merged.npy", merged)
    print(f"Merged image saved in {WORKDIR / 'merged.npy'}")

    # The sharpening will need the corona and the prominences separately.
    gray, _corona, _prominences = make_gray(merged, image_infos)
    Image.fromarray((gray * 255).astype(np.uint8)).save(WORKDIR / "gray.png")
    print(f"Gray image saved in {WORKDIR / 'gray.png'}")


if __name__ == "__main__":
    main()
