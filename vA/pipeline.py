#!/usr/bin/env python3
"""vA -- clean-room rebuild of the eclipse pipeline.

For now this runs ingestion + dark calibration + flat-field fit: find the lights/ frames
and print the per-exposure-time groups, then fit the dark-current model from darks/ and
the flat-field model from flats/. Later stages layer on top.
"""

import argparse
import sys
from pathlib import Path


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
from eclipse_vA.darkcal import fit_dark_model, print_report
from eclipse_vA.flatcal import fit_flat_model, print_report as print_flat_report

DEFAULT_NEF_DIR = Path("/home/slavik/e202602_eclipse/my_raws")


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


if __name__ == "__main__":
    main()
