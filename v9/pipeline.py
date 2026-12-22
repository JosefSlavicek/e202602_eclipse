#!/usr/bin/env python3
"""Full eclipse image processing pipeline."""

import os
import sys
from pathlib import Path


def _find_package_root() -> Path:
    cwd = Path(__file__).parent.resolve()
    if (cwd / "eclipse_v9").is_dir():
        return cwd
    raise RuntimeError("Could not find eclipse_v9 package alongside this script.")


ROOT = _find_package_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import pickle

import torch
from eclipse_v9.device import configure_cuda_visible_devices, require_cuda, seed_everything
from eclipse_v9 import calib as ca
from eclipse_v9 import darkcal as dc
from eclipse_v9 import flatcal as fc
from eclipse_v9 import rawprep as rp
from eclipse_v9 import stage0 as s0
from eclipse_v9 import stage1 as s1
from eclipse_v9 import stage2 as s2
from eclipse_v9.inputs import make_source, attach_source
from eclipse_v9.color import COLOR_MODES, merge_color
from eclipse_v9.merge import MERGE_MODES, merge_to_composite
from eclipse_v9.stage3 import (
    RADIAL_MODES,
    Stage3Context,
    crop_and_save_composite,
    fft_unsharp_and_save,
    load_calibration,
    load_inputs,
    radial_normalize_display,
    rgb_vignette_and_radial_pickle,
)

SEED = 24601  # fixed, so reruns give the same result


def _parse_args():
    ap = argparse.ArgumentParser(description="Eclipse v9 pipeline")
    ap.add_argument("--nef-dir", type=Path,
                    default=Path(os.environ.get("ECLIPSE_V9_NEF_DIR", "/home/slavik/e202602_eclipse/my_raws")))
    ap.add_argument("--workdir", type=Path, default=None,
                    help="Default /home/slavik/tmp/eclipse_v9_run, or $ECLIPSE_V9_WORKDIR.")
    ap.add_argument("--exposure-group-subsample", type=int,
                    default=int(os.environ.get("ECLIPSE_V9_EXPOSURE_GROUP_SUBSAMPLE", "1")),
                    help="Keep ~1/N of the exposure groups (1=all, 2=half, ...); shortest and "
                         "longest are always kept. For faster iteration, not a free speedup.")
    ap.add_argument("--calib-mode", default="torch", choices=list(ca.CALIB_MODES),
                    help="Radiometric calibration: malik (Debevec-Malik + clamped shutter "
                         "corrections), linear (reported shutter times, linear sensor), "
                         "torch (default; trainable times + near-linear response curve). Its pickle "
                         "is v9-calib-<mode>.pkl; stage-3 outputs go to <workdir>/calib_<mode>/.")
    ap.add_argument("--radial-mode", default="v2", choices=list(RADIAL_MODES),
                    help="Display normalization in stage 3: v2 (default; glow subtraction, exact "
                         "per-ring log normalization, coarse angular contrast compression) or "
                         "legacy (ring + ±27° arc mean tone map, p3 stretch).")
    ap.add_argument("--merge-mode", default="per_frame", choices=list(MERGE_MODES),
                    help="Pixels near the moon: per_frame (default; every frame is used wherever its "
                         "own moon is not in the way, with refined per-frame alignment; shows "
                         "~20 px more of the inner corona) or common (blank the union of all moon "
                         "disks).")
    ap.add_argument("--color", default="all", choices=["all", *COLOR_MODES],
                    help="Final image(s): true colours with the inner corona as white (corona), as "
                         "the camera recorded them, golden from the low sun (daylight), half-way "
                         "(warm), daylight shifted to butter yellow (butter), daylight with "
                         "near-black sky and unburnt highlights (gold), gold with deep blue sky (dusk), dusk that "
                         "shines (dusk_glow_soft/medium/strong), or gray tinted blue "
                         "(false). Default: all. True colours need "
                         "--merge-mode per_frame.")
    ap.add_argument("--start-stage", type=int, default=0, choices=[0, 1, 2, 3, 4],
                    help="Resume from an earlier run's saved files: 3 skips straight to "
                         "calibration, 4 to stage 3.")
    return ap.parse_args()


if __name__ == "__main__":
    configure_cuda_visible_devices()
    require_cuda()

    args = _parse_args()
    if args.merge_mode != "per_frame" and args.color not in ("all", "false"):
        raise SystemExit("--color: true colours need --merge-mode per_frame")
    seed_everything(SEED)
    if args.workdir is not None:
        WORKDIR = args.workdir
    elif "ECLIPSE_V9_WORKDIR" in os.environ:
        WORKDIR = Path(os.environ["ECLIPSE_V9_WORKDIR"])
    else:
        WORKDIR = Path("/home/slavik/tmp/eclipse_v9_run")
    WORKDIR.mkdir(parents=True, exist_ok=True)

    PK_STAGE0 = WORKDIR / "v9-stage0.pkl"
    PK_STAGE1 = WORKDIR / "v9-stage1.pkl"
    PK_STAGE2 = WORKDIR / "v9-stage2.pkl"
    PK_CALIB = WORKDIR / f"v9-calib-{args.calib_mode}.pkl"
    PK_CALIB_SAMPLES = WORKDIR / "v9-calib-samples.pkl"   # shared by all calibration modes
    STAGE3_DIR = WORKDIR / f"calib_{args.calib_mode}"
    PK_DARK = WORKDIR / "v9-dark.pkl"
    PK_FLAT = WORKDIR / "v9-flat.pkl"
    RAWPREP_DIR = WORKDIR / "rawprep"      # per-frame overburn mask + weight, straight off the raw
    CORRECTED_DIR = WORKDIR / "corrected"  # per-frame after dark/flat correction

    source = make_source(nef_dir=args.nef_dir)
    print(f"Input mode: {source.kind}")
    print(f"Workdir:    {WORKDIR}")
    print(f"Calib mode: {args.calib_mode} -> {PK_CALIB.name}, stage-3 outputs in {STAGE3_DIR}")

    # --- Raw prep ---
    # We decode every raw frame once. From that raw decode we measure which pixels are
    # overburned (saturated) and how much weight the frame gets in the merge. Both need
    # the untouched sensor reading, so this has to happen before dark/flat correction.
    print("\n=== Raw prep: overburn mask + merge weight, from the raw decode ===")
    light_infos = source.scan()
    rp.run(light_infos, cache_dir=RAWPREP_DIR)

    # --- Dark model ---
    # Doesn't need a shutter-time correction (see darkcal.py), so it can run before we've
    # even looked at the light frames.
    print("\n=== Dark model: per-pixel bias + rate from the darks/ bracket ===")
    dark_dir = args.nef_dir / "darks"
    dark_model = dc.run(dark_dir, out_pkl=PK_DARK)

    # --- Flat field ---
    # Corrects vignetting and per-pixel sensor quirks. We only fit it if a flats/ folder exists.
    flat_dir = args.nef_dir / "flats"
    flat_model = None
    if flat_dir.is_dir():
        print("\n=== Flat model: per-pixel correction from the flats/ bracket ===")
        flat_model = fc.run(flat_dir, dark_model=dark_model, out_pkl=PK_FLAT)

    # --- Apply dark/flat ---
    print("\n=== Apply dark/flat correction, save the corrected frames ===")
    rp.apply_corrections(
        light_infos, cache_dir=RAWPREP_DIR, corrected_dir=CORRECTED_DIR,
        dark_model=dark_model, flat_model=flat_model,
    )
    source.set_cache_dirs(raw_cache_dir=RAWPREP_DIR, corrected_dir=CORRECTED_DIR)

    device = torch.device("cuda")

    # --- Stage 0 ---
    if args.start_stage <= 0:
        print("=== Stage 0: ingest, moon detection, intra-exposure registration ===")

        image_infos = s0.get_image_infos(source)
        print(f"Found {len(image_infos)} images, first: {image_infos[0].path}")

        exposure_groups = s0.group_by_exposure(image_infos)
        exposure_groups = s0.subsample_exposure_groups(exposure_groups, args.exposure_group_subsample)
        image_infos = [ii for group in exposure_groups.values() for ii in group]

        s0.detect_moons(image_infos)
        print("Exposure groups after moon detection:")
        s0.print_exposure_groups_stats(exposure_groups)

        print("Pruning failed moon estimations")
        s0.prune_moon_info_for_radius_outliers(exposure_groups)

        interp = s0.interpolate_missing_moons(image_infos, exposure_groups)
        s0.set_moon_position_std(image_infos, exposure_groups, interp)

        reg = s0.register_intra_exposure_pairs(exposure_groups)
        s0.save_pickle(exposure_groups, reg, PK_STAGE0)
        print(f"Stage 0 done → {PK_STAGE0}")

    # --- Stage 1 ---
    if args.start_stage <= 1:
        print("\n=== Stage 1: prune stacks, global pose fit per exposure ===")

        exposure_groups, reg = s1.load(PK_STAGE0)
        attach_source(exposure_groups, source)
        s1.prune_groups(exposure_groups, reg)

        opt_results = s1.optimize_poses_and_debug(exposure_groups, reg, device)

        s1.save_pickle(PK_STAGE1, exposure_groups, reg, opt_results)
        print(f"Stage 1 done → {PK_STAGE1}")

    # --- Stage 2 ---
    if args.start_stage <= 2:
        print("\n=== Stage 2: linear-in-time cross-exposure chain ===")

        exposure_groups, reg, opt_results = s2.load(PK_STAGE1)
        exposure_times_sorted = sorted(exposure_groups.keys())
        # Same choice as stage 3/calibration: the third-shortest exposure is the reference.
        t_ref = exposure_times_sorted[2] if len(exposure_times_sorted) > 2 else exposure_times_sorted[0]

        direct_chains, meta = s2.run(
            exposure_groups, reg, opt_results, exposure_times_sorted, t_ref
        )
        s2.save_pickle(PK_STAGE2, direct_chains, meta)
        print(f"Stage 2 done → {PK_STAGE2}")

    # --- Calibration ---
    # From here on, the actual brightness comes from this calibration, not from the
    # cross-exposure registration.
    if args.start_stage <= 3:
        print(f"\n=== Calibration ({args.calib_mode}): response curve + shutter corrections ===")

        exposure_groups, _reg, opt_results = s2.load(PK_STAGE1)
        attach_source(exposure_groups, source)
        with open(PK_STAGE2, "rb") as fd:
            direct_chains = pickle.load(fd)
            calib_meta = pickle.load(fd)
        vx, vy, r_rate = calib_meta["velocities"]
        print(f"Direct chain velocities: sky ({vx:+.3f}, {vy:+.3f}) px/s, rotation rate {r_rate:+.3f} deg/s")

        # Same choice as stage 3: drop the two shortest exposures, reference is the third-shortest.
        exposure_times_sorted = sorted(exposure_groups.keys())[2:]
        calib_result = ca.run(
            exposure_groups, opt_results, exposure_times_sorted, direct_chains,
            exposure_times_sorted[0], device,
            mode=args.calib_mode, n_exposure_refine=ca.N_EXPOSURE_REFINE, out_pkl=PK_CALIB,
            samples_pkl=PK_CALIB_SAMPLES,
            # samples depend only on stages 0-2: reuse them unless those were just rerun
            reuse_samples=args.start_stage >= 3,
        )
        print(f"Calibration done → {PK_CALIB}")


    # --- Stage 3 ---
    print("\n=== Stage 3: reference merge, radial tone, FFT sharpen, RGB ===")

    ctx = Stage3Context(workdir=WORKDIR, out_dir=STAGE3_DIR, radial_mode=args.radial_mode,
                         merge_mode=args.merge_mode)
    print(f"Radial mode: {args.radial_mode}, merge mode: {args.merge_mode}")
    load_inputs(ctx)
    attach_source(ctx.exposure_groups, source)
    print("Merge: per-frame physical brightness, weighted by measurement confidence")
    load_calibration(ctx, source, PK_CALIB)
    merge_to_composite(ctx, source)
    crop_and_save_composite(ctx)
    radial_normalize_display(ctx)
    fft_unsharp_and_save(ctx)
    modes = list(COLOR_MODES) if args.color == "all" else [args.color]
    if args.merge_mode != "per_frame" and args.color == "all":
        modes = ["false"]
    if any(m != "false" for m in modes):
        merge_color(ctx, source, dark_dir, WORKDIR / "v9-dark-rgb.npz")
    for ctx.color_mode in modes:
        rgb_vignette_and_radial_pickle(ctx)

    print("\nPipeline complete. Outputs in", WORKDIR)
