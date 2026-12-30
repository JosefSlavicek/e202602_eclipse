"""NEF ingestion: find the frames, read their exposure time and timestamp.

Everything the pipeline needs about a frame is in ImageInfo. The source just knows
how to enumerate frames and read one; later stages read the same records and pick off
what they need.
"""

import collections
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import tqdm
import exiftool
import rawpy

# The Z6's decoded usable range, used to turn the raw pixel mean into a brightness in [0, 1].
BLACK_LEVEL = 1008
WHITE_LEVEL = 16383
RAW_SPAN = float(WHITE_LEVEL - BLACK_LEVEL)


def enumerate_frames(folder):
    """Sorted list of .NEF/.nef files directly inside `folder`."""
    folder = Path(folder)
    return sorted(list(folder.glob("*.NEF")) + list(folder.glob("*.nef")))


def decode_nef_rgb(path, color_space=rawpy.ColorSpace.sRGB):
    """Decode a .NEF to a linear (H, W, 3) uint16 array via rawpy."""
    with rawpy.imread(str(path)) as raw:
        # user_flip=0: never rotate, so that a pixel is the same sensor spot in every frame.
        return raw.postprocess(
            gamma=(1, 1), no_auto_bright=True, output_bps=16,
            user_wb=[1.0, 1.0, 1.0, 1.0], user_flip=0,
            output_color=color_space,
        )


def rgb_to_gray(rgb):
    """Mean of R, G, B as float32 in [0, 1]."""
    return rgb.astype(np.float32).mean(axis=2) / 65535.0


def decode_nef_linear(path):
    """Decode a .NEF to a [0,1] float32 array, the mean of R, G, B."""
    return rgb_to_gray(decode_nef_rgb(path))


@dataclass
class ImageInfo:
    """One frame: where it lives and what it was."""

    path: Path
    width: int
    height: int
    avg_brightness: float
    timestamp: float
    exposure_time: float
    moon: tuple = None   # (i, j, radius) in pixels, set by moon.detect_moons, made exact by
                         # moon_edge.refine_moons
    shift: tuple = None  # (i, j) in pixels, moves the light onto the others, set by
                         # register.register_lights
    gain: float = None   # brightness compared with the other lights, NaN if it could not be
                         # measured, set by brightness.measure_gains


def get_info_from_exif(img_path: Path):
    """(exposure_time, timestamp) from the file's EXIF metadata."""
    with exiftool.ExifToolHelper() as et:
        metadata = et.get_metadata(str(img_path))[0]

    exposure_time = metadata.get("EXIF:ExposureTime")
    assert exposure_time is not None
    assert isinstance(exposure_time, (int, float)), type(exposure_time)

    subsec_date_time_original = metadata.get("Composite:SubSecDateTimeOriginal")
    assert subsec_date_time_original is not None
    assert re.match(
        r"\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}\.\d{2}[-+]\d{2}:\d{2}",
        subsec_date_time_original,
    ), subsec_date_time_original

    expected_format = "%Y:%m:%d %H:%M:%S.%f%z"
    try:
        dt = datetime.strptime(subsec_date_time_original, expected_format)
        timestamp = dt.timestamp()
    except ValueError as e:
        raise ValueError(
            f"Failed to parse DateTime '{subsec_date_time_original}' in {img_path}: {e}"
        )
    return float(exposure_time), timestamp


class NefSource:
    """Reads the lights/ folder of a NEF-only run."""

    def __init__(self, nef_dir):
        # nef_dir is the my_raws/-style parent holding lights/, darks/, flats/;
        # only the frames under lights/ are read here.
        self.nef_dir = Path(nef_dir) / "lights"

    def scan(self):
        """Enumerate all frames: size, average brightness, exposure time, timestamp."""
        infos = []
        for nef in enumerate_frames(self.nef_dir):
            with rawpy.imread(str(nef)) as raw:
                vis = raw.raw_image_visible
                h, w = int(vis.shape[0]), int(vis.shape[1])
                mean_code = float(vis.astype(np.float32).mean())
            avg_brightness = max(0.0, (mean_code - BLACK_LEVEL) / RAW_SPAN)
            exposure_time, timestamp = get_info_from_exif(nef)
            infos.append(ImageInfo(
                path=nef, width=w, height=h,
                avg_brightness=avg_brightness,
                timestamp=timestamp, exposure_time=exposure_time,
            ))
        return infos


def get_image_infos(source):
    """Enumerate every frame via the source, sorted by brightness (dimmest first)."""
    image_infos = list(tqdm.tqdm(source.scan(), desc="First scan of images"))

    assert image_infos, "no frames found -- is --nef-dir pointing at the right folder?"
    for ii in image_infos:
        assert 0.0 <= ii.avg_brightness <= 1.0, (ii.path, ii.avg_brightness)
    assert all(
        ii.width == image_infos[0].width and ii.height == image_infos[0].height
        for ii in image_infos
    ), "all frames must be the same size"

    image_infos.sort(key=lambda x: x.avg_brightness)
    assert image_infos[-1].avg_brightness > 0.0, (
        "every frame looks black -- are we interpreting the data correctly?")
    return image_infos


def group_by_exposure(image_infos):
    """{exposure_time: [ImageInfo, ...]} -- the frame set the pipeline runs on."""
    groups = collections.defaultdict(list)
    for ii in image_infos:
        groups[ii.exposure_time].append(ii)
    return groups


def print_exposure_groups(exposure_groups):
    """Per-exposure-time summary: how many frames we have and how bright they are."""
    for exposure_time in sorted(exposure_groups):
        group = exposure_groups[exposure_time]
        bright = np.mean([ii.avg_brightness for ii in group])
        print(f"  exposure_time={exposure_time:.5f}s  frames={len(group):3d}  "
              f"mean_brightness={bright:.3f}")
