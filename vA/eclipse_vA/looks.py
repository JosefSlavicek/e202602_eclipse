"""Color the sharpened image: the finished pictures.

The brightness comes from the sharpened gray image, the colors from the merged color image. A
picture is put together like the real scene: sky light of one color everywhere, and on top of it
the corona and the prominences in their own colors.

  daylight      the colors of the camera with white balance for daylight, a bit more saturated. The
                sun was low, so the corona is golden.
  dusk_glow_*   a darker, deep blue sky, highlights that are not burnt, and a glow, so that the
                corona looks like light and not like paint. There are three: soft, medium and
                strong, which differ only in the glow.

Two kinds of brightness are used here. Images and screens use sRGB values: equal steps look equal
to the eye. Light adds up only in linear values, where twice the light is twice the value.

Images are (H, W), or (H, W, 3) for colors, and all of them are numpy arrays.
"""

import numpy as np
import rawpy
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

from eclipse_vA.merge import NO_DATA

XYZ_FROM_SRGB = np.array([[0.4124, 0.3576, 0.1805],
                          [0.2126, 0.7152, 0.0722],
                          [0.0193, 0.1192, 0.9505]])
# How much linear red, green and blue contribute to the brightness that we see.
LUMA = XYZ_FROM_SRGB[1].astype(np.float32)

# Distances here are in moon radii from the center of the moon.
# The color of the sky is measured in the first range, the mean color of the corona in the second.
SKY_RADII = (5.0, 6.0)
CORONA_RADII = (1.15, 1.6)
# Further from the moon the colors get noisy, so they change step by step to more blurred ones:
# (from this distance, to this one, sigma of the blur in pixels).
COLOR_BLURS = ((1.10, 1.25, 1.0), (1.25, 1.6, 3.0), (1.6, 2.2, 8.0))
# In this range they change to the mean color of the corona, further out there is only that.
MEAN_COLOR_RADII = (1.6, 3.0)
SATURATION = 1.15

# Brightness of the sky and the moon as an sRGB value, before the later steps change it.
SKY_DAYLIGHT = 0.14
SKY_DUSK = 0.04
# If a color is too bright for the screen, this share of the problem is solved by making it
# darker, the rest by making it paler.
DARKEN_SHARE = 0.6
# The furthest corner of the image keeps only this fraction of its sRGB values.
CORNER = 0.3

# Gold reaches the limit of the screen at about half the linear brightness of white. So the
# highlights are compressed. Only the image blurred by this sigma is compressed, finer structures
# are added back unchanged. The blurred image may use HIGHLIGHT_RANGE of the possible brightness,
# the rest is room for the structures. The higher the power, the later and harder the compression
# sets in.
HIGHLIGHT_SIGMA_PX = 20.0
HIGHLIGHT_RANGE = 0.92
HIGHLIGHT_POWER = 2.5

# The deep blue sky: curves for red, green and blue, drawn by hand in GIMP. Values are 0 .. 255.
CURVE_IN = (0, 8, 32, 64, 128, 192, 255)
CURVES_OUT = ((-6.3, 1.5, 25.4, 57.5, 123.1, 189.2, 255),
              (5.7, 13.7, 37.5, 68.8, 131.8, 194.0, 255),
              (18.1, 25.9, 49.6, 80.4, 140.1, 195.2, 255))

# The glow, see _add_glow: (falloff, bloom, exposure).
GLOWS = {
    "dusk_glow_soft": (0.22, 0.6, 1.5),
    "dusk_glow_medium": (0.30, 0.9, 1.6),
    "dusk_glow_strong": (0.38, 1.2, 1.7),
}


def _to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _to_srgb(linear):
    return np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * np.maximum(linear, 1e-9) ** (1 / 2.4) - 0.055)


def _ramp(x, start, end):
    """0 up to `start`, 1 from `end` on, a straight line between them."""
    return np.clip((x - start) / (end - start), 0, 1)


# --- the colors


def _camera_to_srgb(nef_path):
    """How to turn camera colors into linear sRGB, apart from their overall brightness.

    The numbers are fixed for each camera model.

    nef_path:  path of any light
    returns:   (3,) array, the daylight white balance: multiply red, green and blue by this first
               (3, 3) array, then multiply by this matrix
    """
    with rawpy.imread(str(nef_path)) as raw:
        camera_from_xyz = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3]
    camera_from_srgb = camera_from_xyz @ XYZ_FROM_SRGB
    white = camera_from_srgb.sum(axis=1)        # what the camera records for daylight white
    return white[1] / white, np.linalg.inv(camera_from_srgb / white[:, None])


def _blur_known(colors, known, sigma):
    """Blur a (H, W, 3) image without mixing in unknown pixels."""
    weight = gaussian_filter(known.astype(np.float32), sigma)
    blurred = [gaussian_filter(colors[..., c] * known, sigma) for c in range(3)]
    return np.stack(blurred, axis=-1) / np.maximum(weight, 1e-4)[..., None]


def _scene_colors(colors, no_data, rings, radii, nef_path):
    """The colors of the corona and the sky, without their brightness.

    colors:    (H, W, 3) float32 array, camera colors, see color.merge_colors
    no_data:   (H, W) bool array, True where the merged image is unknown
    rings:     Rings
    radii:     (H, W) float32 array, distance of each pixel from the moon's center in moon radii
    nef_path:  path of any light
    returns:   linear sRGB with SATURATION, all scaled to a brightness of 1:
      corona   (H, W, 3) float32 array, color of the corona and the prominences at each pixel,
               more blurred further out, and the mean color far out and where unknown
      mean     (3,) float32 array, mean color of the corona
      sky      (3,) float32 array, color of the sky
    """
    white_balance, matrix = _camera_to_srgb(nef_path)

    def to_color(camera):
        """Camera colors to linear sRGB, scaled to a brightness of 1, and more saturated."""
        rgb = np.maximum((camera * white_balance) @ matrix.T, 0.0)
        rgb = rgb / np.maximum(rgb @ LUMA, 1e-9)[..., None]
        return (1.0 + SATURATION * (rgb - 1.0)).astype(np.float32)

    known = ~no_data & (colors.max(axis=-1) > 0)
    sky = np.median(colors[known & (radii > SKY_RADII[0]) & (radii < SKY_RADII[1])], axis=0)
    # There is sky light in front of the corona, too. Without it, its own color is left.
    corona = np.where(known[..., None], colors - sky, 0.0).astype(np.float32)
    inner = corona[known & (radii > CORONA_RADII[0]) & (radii < CORONA_RADII[1])]
    mean = to_color(np.median(inner / inner[:, 1:2], axis=0))

    # Beyond the last distance everything has the mean color, so work in a square around the moon.
    half = int((MEAN_COLOR_RADII[1] + 0.2) * rings.radius)
    i, j = int(rings.center[0]), int(rings.center[1])
    box = np.s_[i - half:i + half, j - half:j + half]
    part = to_color(corona[box])
    for start, end, sigma in COLOR_BLURS:
        t = _ramp(radii[box], start, end)[..., None]
        part = part * (1 - t) + to_color(_blur_known(corona[box], known[box], sigma)) * t
    t = _ramp(radii[box], *MEAN_COLOR_RADII)[..., None]

    result = np.empty_like(corona)
    result[:] = mean
    result[box] = part * (1 - t) + mean * t
    result[~known] = mean
    return result, mean, to_color(sky)


# --- putting color and brightness together


def _colorize(gray, corona, sky, sky_level):
    """Sky light everywhere, and on top of it the corona in its own colors.

    gray:       (H, W) float32 array, sRGB, the sharpened image; is clipped to 0 .. 1
    corona:     (H, W, 3) float32 array, see _scene_colors
    sky:        (3,) float32 array, see _scene_colors
    sky_level:  float, 0 .. 1, sRGB value of the sky
    returns:    (H, W, 3) float32 array, 0 .. 1, sRGB
    """
    brightness = _to_linear(sky_level + (1 - sky_level) * np.clip(gray, 0, 1))
    brightness = brightness[..., None].astype(np.float32)
    sky_brightness = np.float32(_to_linear(sky_level))
    rgb = sky * sky_brightness + corona * (brightness - sky_brightness)

    # A strong color can be too bright for the screen in one channel. Make it a bit darker ...
    darker = np.maximum(rgb.max(axis=-1, keepdims=True), 1.0) ** DARKEN_SHARE
    rgb, brightness = rgb / darker, brightness / darker
    # ... and then as much paler as needed, so that all channels are between 0 and 1.
    color = rgb - brightness
    with np.errstate(divide="ignore", invalid="ignore"):
        room = np.where(color > 0, (1 - brightness) / color,
                        np.where(color < 0, -brightness / color, np.inf))
    strength = np.clip(room.min(axis=-1, keepdims=True), 0, 1)
    return _to_srgb(np.clip(brightness + strength * color, 0, 1)).astype(np.float32)


def _compress_highlights(gray, mean_color, no_data):
    """Make the brightest areas darker, until gold fits on the screen.

    gray:        (H, W) float32 array, 0 .. 1, sRGB
    mean_color:  (3,) float32 array, mean color of the corona
    no_data:     (H, W) bool array, True where the merged image is unknown
    returns:     (H, W) float32 array, sRGB, can be slightly outside of 0 .. 1
    """
    # The brightest value that is possible in this color, without the room for the structures.
    limit = HIGHLIGHT_RANGE * float(_to_srgb(1.0 / mean_color.max()))
    known = (~no_data).astype(np.float32)
    blurred = (gaussian_filter(gray * known, HIGHLIGHT_SIGMA_PX)
               / np.maximum(gaussian_filter(known, HIGHLIGHT_SIGMA_PX), 1e-3))
    # Nearly unchanged for small values, and `limit` for 1.
    p = HIGHLIGHT_POWER
    compressed = blurred / (1 + blurred ** p * (limit ** -p - 1)) ** (1 / p)
    return np.where(no_data, 0.0, gray - blurred + compressed)


def _darken_corners(rgb, rings):
    """Vignette: gradually darker towards the corners.

    rgb:      (H, W, 3) float32 array
    returns:  (H, W, 3) float32 array
    """
    distance = rings.distance.cpu().numpy()
    bell = np.exp(-0.5 * (distance / distance.max()) ** 2)      # 1 at the moon
    dark = (1 - bell) / (1 - np.exp(-0.5))                      # 1 in the furthest corner
    return rgb * (1 - (1 - CORNER) * dark)[..., None].astype(np.float32)


def _make_sky_blue(rgb):
    """Apply the curves.

    rgb:      (H, W, 3) float32 array, 0 .. 1, sRGB
    returns:  (H, W, 3) float32 array, 0 .. 1, sRGB
    """
    result = np.empty_like(rgb)
    for c, curve in enumerate(CURVES_OUT):
        result[..., c] = PchipInterpolator(CURVE_IN, curve)(rgb[..., c] * 255.0) / 255.0
    return np.clip(result, 0, 1)


# --- the glow


def _blur_fast(img, sigma, step):
    """Wide Gaussian blur of an (H, W) image, calculated on a grid that is coarser by `step`."""
    H, W = img.shape
    padded = np.pad(img, ((0, -H % step), (0, -W % step)), mode="edge")
    small = padded.reshape(padded.shape[0] // step, step, -1, step).mean(axis=(1, 3))
    small = gaussian_filter(small, sigma / step, mode="nearest")
    i, j = ((np.arange(n) + 0.5) / step - 0.5 for n in (H, W))
    return map_coordinates(small, np.meshgrid(i, j, indexing="ij"), order=1,
                           mode="nearest").astype(np.float32)


def _add_glow(rgb, merged, radii, falloff, bloom, exposure):
    """Make the corona look like light instead of paint.

    The picture is evenly bright, to show the structures everywhere. But a surface that is evenly
    bright looks painted. So the light above the sky is changed in three steps:
      falloff   multiply it by (true brightness) ** falloff: brighter where the corona is really
                bright, mostly close to the moon, and darker where it is faint
      bloom     add light that spills over to the surroundings, a little of it over the moon, too
      exposure  like on film, the brightest parts turn pale instead of burning out

    rgb:       (H, W, 3) float32 array, 0 .. 1, sRGB
    merged:    (H, W) float32 array, the true brightness with the sky, NO_DATA where unknown
    radii:     (H, W) float32 array, distance of each pixel from the moon's center in moon radii
    falloff, bloom, exposure:  floats, how strong each of them is
    returns:   (H, W, 3) float32 array, 0 .. 1, sRGB
    """
    no_data = merged == NO_DATA
    known = (~no_data).astype(np.float32)
    # The sky of this picture, where nearly no corona is left. Nothing gets darker than this, so
    # the corners become a bit brighter again.
    far_out = (radii > 8.0) & (radii < 8.6)
    linear = _to_linear(rgb).astype(np.float32)
    sky = np.median(linear[far_out], axis=0)
    light = np.maximum(linear - sky, 0)

    def blur_known(img, sigma, step, min_weight):
        return (_blur_fast(img * known, sigma, step)
                / np.maximum(_blur_fast(known, sigma, step), min_weight))

    true_brightness = blur_known(np.where(no_data, 0, merged), 24, 8, 0.02)
    true_brightness = np.maximum(true_brightness - np.median(merged[far_out]), 1e-4)     # no sky

    # Prominences are dimmed and get less bloom, so that they stay pink. They are much redder than
    # the corona, where red / green is 2 at most. The mask is 0 up to 2.4 and 1 from 3.4 on, and
    # only used close to the moon, where the true brightness is above 0.8.
    redness = light[..., 0] / np.maximum(light[..., 1], 1e-4)
    prominence = np.clip(redness - 2.4, 0, 1) * (true_brightness > 0.8) * known
    prominence = gaussian_filter(prominence.astype(np.float32), 1.0)[..., None]

    # Falloff. It is never below 0.6, so that the ends of the streamers stay visible.
    gain = (0.6 ** 4 + np.minimum(true_brightness ** falloff, 6) ** 4) ** 0.25
    # The glow makes fine structures softer, so give them a bit more contrast first.
    brightness = light @ LUMA
    blurred = blur_known(brightness, 14, 4, 0.05)
    gain = gain * np.clip(1 + 0.25 * (brightness - blurred) / np.maximum(blurred, 0.004), 0.4, 1.8)
    light = light * (gain * known)[..., None]
    # A bit more saturation, and darker prominences.
    brightness = (light @ LUMA)[..., None]
    light = np.maximum(brightness + 1.12 * (light - brightness), 0) * (1 - 0.62 * prominence)

    # Bloom, narrow and wide.
    source = light * (1 - 0.7 * prominence)
    glow = np.zeros_like(light)
    for sigma, share, step in ((10, 0.35, 4), (40, 0.35, 8), (160, 0.30, 8)):
        for c in range(3):
            glow[..., c] += share * _blur_fast(source[..., c], sigma, step)
    glow = glow * np.where(no_data, 0.15, 1.0)[..., None].astype(np.float32)
    light = light + bloom * glow * (1 - 0.5 * prominence)

    # Exposure: approaches white more and more slowly.
    linear = sky + (1 - np.exp(-exposure * light)) * (1 - sky)
    return np.clip(_to_srgb(linear), 0, 1).astype(np.float32)


def make_looks(sharpened, colors, merged, rings, nef_path):
    """All finished pictures.

    sharpened:  (H, W) float32 array, 0 .. 1, see sharpen.sharpen
    colors:     (H, W, 3) float32 array, camera colors, see color.merge_colors
    merged:     (H, W) float32 array, the true brightness, NO_DATA where unknown
    rings:      Rings
    nef_path:   path of any light, to look up the camera model
    returns:    dict, name of the look: (H, W, 3) float32 array, 0 .. 1, sRGB
    """
    no_data = merged == NO_DATA
    radii = rings.distance.cpu().numpy() / rings.radius
    corona, mean_color, sky = _scene_colors(colors, no_data, rings, radii, nef_path)

    looks = {"daylight": _darken_corners(_colorize(sharpened, corona, sky, SKY_DAYLIGHT), rings)}

    gray = _compress_highlights(sharpened, mean_color, no_data)
    dusk = _make_sky_blue(_darken_corners(_colorize(gray, corona, sky, SKY_DUSK), rings))
    for name, strengths in GLOWS.items():
        looks[name] = _add_glow(dusk, merged, radii, *strengths)
    return looks
