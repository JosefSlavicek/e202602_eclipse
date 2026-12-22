"""True colours: a colour merge of the raw frames, and colouring of the processed grayscale image.

The rest of the pipeline works on one gray value per pixel. Here the frames are decoded again in
camera RGB and merged with exactly the same poses, weights and masks as the gray merge (needs
merge_mode "per_frame"), so that only the *ratios* between the channels matter: whatever scales a
frame as a whole (exposure, transparency, flat field) cancels.

The sun was low, which has two effects:
  dispersion  The atmosphere displaces red and blue by a fraction of a pixel in opposite
              directions (coloured edges on the limb and prominences). Measured from coronal
              structure and undone while warping.
  reddening   Blue light is scattered away, so the corona is golden. White balance "daylight" keeps
              that (what the camera recorded); "corona" takes the inner corona as white (it is
              scattered sunlight), i.e. the view without reddening: white corona, blue sky;
              "warm" is half-way, like an eye partly adapted to the warm light; "butter" is a
              matter of taste: daylight shifted from orange to yellow, slightly lighter;
              "gold" has the daylight colours, a near-black sky and unburnt highlights;
              "dusk" is "gold" with a deep blue sky (hand-made tone curves);
              "dusk_glow_soft/medium/strong" make "dusk" shine (add_glow).

The final image is built like the real scene: sky light of one colour everywhere, plus corona and
prominences in their own colour, with the brightness of the processed grayscale image.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import tqdm
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

from eclipse_v9.align import TRANS_D, frame_chain
from eclipse_v9.merge import LIMB_FULL_PX, LIMB_MIN_PX
from eclipse_v9.warp import warp_to_ref

# White reference per mode: how much of the low-sun reddening is removed in (R, B) for corona and
# prominences, and for the sky. 0 = daylight white balance, 1 = inner corona is white.
WHITE = {
    "corona": ((1.0, 1.0), (1.0, 1.0)),
    "warm": ((0.5, 0.5), (0.5, 0.5)),
    "butter": ((0.35, 0.15), (0.10, 0.10)),    # daylight with less red: yellow instead of orange/brown
    "daylight": ((0.0, 0.0), (0.0, 0.0)),
    "gold": ((0.0, 0.0), (0.0, 0.0)),          # daylight colours, near-black sky, highlights fitted
    "dusk": ((0.0, 0.0), (0.0, 0.0)),          # gold + TONE_CURVES: deep blue sky
}
MIDTONES = {"butter": 0.85}        # exponent on the gray image (< 1: lighter); dark yellow looks brown
FLOORS = {"gold": 0.04, "dusk": 0.04}             # instead of FLOOR
FIT_HIGHLIGHTS = ("gold", "dusk")          # see colorize
# Final per-channel curves on the finished image, in 8-bit levels. "dusk" was drawn by hand in GIMP
# on top of "gold" (shadows: less red, a bit more green, more blue) and fitted here.
TONE_CURVE_X = (0, 8, 32, 64, 128, 192, 255)
TONE_CURVES = {
    "dusk": ((-6.3, 1.5, 25.4, 57.5, 123.1, 189.2, 255),
             (5.7, 13.7, 37.5, 68.8, 131.8, 194.0, 255),
             (18.1, 25.9, 49.6, 80.4, 140.1, 195.2, 255)),
}
# Glow on top of a finished look, see add_glow: (falloff, bloom, exposure).
GLOWS = {
    "dusk_glow_soft": (0.22, 0.6, 1.5),
    "dusk_glow_medium": (0.30, 0.9, 1.6),
    "dusk_glow_strong": (0.38, 1.2, 1.7),
}
COLOR_MODES = (*WHITE, *GLOWS, "false")   # "false": the old gray tinted blue
RAW_SAT = 0.93               # camera channel level treated as saturated (any channel)
N_WORKERS = 8
FLOOR = 0.14                 # display level of the sky far out and of the moon (sRGB-encoded)
SATURATION = 1.15
FIT_P = 2.5                  # knee of the highlight compression (larger: harder, later)
FIT_SIGMA = 20.0             # px; structure finer than this keeps its contrast
FIT_MARGIN = 0.92            # room left for that structure above the broad brightness
GAMUT_DARKEN = 0.6           # colours too bright for sRGB: share fixed by darkening, rest by fading

XYZ_FROM_SRGB = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
LUMA = XYZ_FROM_SRGB[1]


def decode_camera_rgb(path) -> np.ndarray:
    """Demosaiced linear camera RGB in [0, 1]: no white balance, no colour matrix."""
    import rawpy
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, user_flip=0,
                              user_wb=[1.0, 1.0, 1.0, 1.0], output_color=rawpy.ColorSpace.raw)
    return rgb.astype(np.float32) / 65535.0


def camera_to_srgb(path):
    """(daylight white balance (G = 1), 3x3 matrix balanced camera RGB -> linear sRGB)."""
    import rawpy
    with rawpy.imread(str(path)) as raw:
        cam_xyz = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3]
    m = cam_xyz @ XYZ_FROM_SRGB
    white = m.sum(1)                              # camera response to daylight white
    wb = 1.0 / white
    return wb / wb[1], np.linalg.inv(m / white[:, None])


def dark_rgb(dark_dir, cache: Path):
    """Per-pixel, per-channel dark model bias + rate * t (same as darkcal.py); cached."""
    from eclipse_v9.darkcal import _dark_files
    from eclipse_v9.stage0 import get_info_from_exif
    cache = Path(cache)
    if cache.is_file():
        with np.load(cache) as z:
            return z["bias"], z["rate"]
    files = _dark_files(dark_dir)
    t = np.array([float(get_info_from_exif(f)[0]) for f in files])
    Sy = Sty = 0.0
    with ThreadPoolExecutor(N_WORKERS) as ex:
        for q in tqdm.tqdm(range(0, len(files), N_WORKERS), desc="dark decode (RGB)"):
            for ti, a in zip(t[q:q + N_WORKERS], ex.map(decode_camera_rgb, files[q:q + N_WORKERS])):
                Sy = Sy + a.astype(np.float64)
                Sty = Sty + ti * a.astype(np.float64)
    S0, S1, S2 = len(t), t.sum(), (t ** 2).sum()
    det = S0 * S2 - S1 ** 2
    bias = ((S2 * Sy - S1 * Sty) / det).astype(np.float32)
    rate = ((S0 * Sty - S1 * Sy) / det).astype(np.float32)
    np.savez(cache, bias=bias, rate=rate)
    return bias, rate


@torch.no_grad()
def _merge_rgb(ctx, source, dark, which, chan_shift):
    """Weighted mean camera RGB of the frames `which` on the reference grid, (3, H, W) tensor."""
    al, dev = ctx.alignment, ctx.device
    bias, rate = (torch.from_numpy(a).permute(2, 0, 1) for a in dark)
    H, W = bias.shape[1:]
    rows = torch.arange(H, device=dev, dtype=torch.float32).view(-1, 1)
    cols = torch.arange(W, device=dev, dtype=torch.float32).view(1, -1)
    lut = torch.from_numpy(al.trans.astype(np.float32)).to(dev)
    num = torch.zeros((3, H, W), device=dev, dtype=torch.float32)
    den = torch.zeros((3, H, W), device=dev, dtype=torch.float32)
    infos = [ctx.exposure_groups[e][k] for e, k in al.frames]
    with ThreadPoolExecutor(N_WORKERS) as ex:
        for q in tqdm.tqdm(range(0, len(which), N_WORKERS), desc="Colour merge"):
            part = which[q:q + N_WORKERS]
            for f, rgb in zip(part, ex.map(decode_camera_rgb, [infos[f].path for f in part])):
                ii, te = infos[f], source.effective_exposure(infos[f])
                x = torch.from_numpy(rgb).permute(2, 0, 1)
                sat = (x.max(0).values >= RAW_SAT).to(dev, torch.float32)
                sat = torch.nn.functional.max_pool2d(sat[None, None], 5, 1, 2)[0, 0]
                w = source.load_weight(ii, dev) * (~source.load_overburn(ii, dev)) * (1 - sat)
                d = torch.hypot(rows - float(al.moon[f, 0]), cols - float(al.moon[f, 1])) - al.moon_r
                u = ((d - LIMB_MIN_PX) / (LIMB_FULL_PX - LIMB_MIN_PX)).clamp(0, 1)
                ramp = u * u * (3 - 2 * u) * te
                p = (d / float(TRANS_D[1] - TRANS_D[0])).clamp(0, len(lut) - 1.001)
                i0 = p.floor().long()
                gain = (lut[i0] + (p - i0) * (lut[i0 + 1] - lut[i0])) * float(al.gain[f]) * te
                for c in range(3):
                    # shift of the channel: the moon edge moves with it, so d stays valid
                    tr = frame_chain(ctx, *al.frames[f], al.shift[f] - chan_shift[c])
                    v = (x[c] - bias[c] - rate[c] * float(ii.exposure_time)).to(dev)
                    num[c] += ramp * warp_to_ref(w * v, tr, H, W, dev) / gain
                    den[c] += ramp * warp_to_ref(w, tr, H, W, dev)
    return torch.where(den > 0, num / den.clamp(min=1e-20), torch.zeros_like(num))


def measure_dispersion(rgb, ci, cj, moon_r, half=1100):
    """Displacement (i, j) in px of every channel relative to green, from band-passed structure."""
    q = int(half)
    y, x = int(ci) - q, int(cj) - q
    L = np.log(np.clip(rgb[:, y:y + 2 * q, x:x + 2 * q].astype(np.float64), 1e-5, None))
    r = np.hypot(np.arange(2 * q)[:, None] + y - ci, np.arange(2 * q)[None] + x - cj)
    m = (r > moon_r + 40) & (r < 3.0 * moon_r)
    B = [gaussian_filter(a, 3.0) - gaussian_filter(a, 12.0) for a in L]
    out = np.zeros((3, 2))
    for c in (0, 2):
        gi, gj = np.gradient(0.5 * (B[c] + B[1]))
        A = np.stack([-gi[m], -gj[m], B[1][m]], 1)       # 3rd: contrast difference
        v = (B[c] - B[1])[m]
        g = np.ones(len(v), bool)
        for _ in range(4):
            sol = np.linalg.lstsq(A[g], v[g], rcond=None)[0]
            res = np.abs(v - A @ sol)
            g = res < 4 * np.median(res)
        out[c] = sol[:2]
    return out


def merge_color(ctx, source, dark_dir, dark_cache) -> None:
    """Sets ctx.color_crop: (H, W, 3) merged linear camera RGB on the cropped reference grid."""
    assert ctx.alignment is not None, "true colours need merge_mode 'per_frame'"
    dark = dark_rgb(dark_dir, dark_cache)
    al = ctx.alignment
    n = len(al.frames)
    ci, cj = al.moon.mean(0)
    shift = np.zeros((3, 2))
    sub = list(range(0, n, 3))
    for _ in range(2):
        shift += measure_dispersion(_merge_rgb(ctx, source, dark, sub, shift).cpu().numpy(), ci, cj, al.moon_r)
    print(f"Atmospheric dispersion: red ({shift[0, 0]:+.2f}, {shift[0, 1]:+.2f}) px, "
          f"blue ({shift[2, 0]:+.2f}, {shift[2, 1]:+.2f}) px relative to green -- corrected")
    rgb = _merge_rgb(ctx, source, dark, list(range(n)), shift)
    rgb = rgb[:, ctx.r_lo:ctx.r_hi + 1, ctx.c_lo:ctx.c_hi + 1].permute(1, 2, 0).cpu().numpy()
    ctx.color_crop = rgb
    ctx.color_dispersion = shift
    np.save(ctx.out_dir / "v9-stage3_color.npy", rgb)
    print(f"Saved {ctx.out_dir / 'v9-stage3_color.npy'} (linear camera RGB)")


def _smooth(rgb, valid, sigma):
    m = gaussian_filter(valid.astype(np.float32), sigma)
    return np.stack([gaussian_filter(rgb[..., c] * valid, sigma) for c in range(3)], -1) / np.maximum(m, 1e-4)[..., None]


def scene_colors(cam, hole, ci, cj, moon_r, raw_path, mode):
    """(corona colour (H, W, 3), sky colour (3,)): linear sRGB with luminance 1.

    The sky is measured 5-6 moon radii out and subtracted before taking the colour of corona and
    prominences. Close to the limb colour has full resolution; further out it is averaged more and
    more and by 3 radii becomes the mean corona colour (electron scattering has no colour of its
    own, and what is left there is mostly noise and glow)."""
    wb, M = camera_to_srgb(raw_path)
    r = np.hypot(np.arange(cam.shape[0], dtype=np.float32)[:, None] - ci,
                 np.arange(cam.shape[1], dtype=np.float32)[None] - cj) / moon_r
    valid = ~hole & np.isfinite(cam).all(-1) & (cam.max(-1) > 0)
    sky = np.median(cam[valid & (r > 5.0) & (r < 6.0)], axis=0)
    cam = np.where(valid[..., None], cam - sky, 0.0).astype(np.float32)
    inner = cam[valid & (r > 1.15) & (r < 1.6)]
    corona = np.median(inner / inner[:, 1:2], axis=0)

    def balance(weights):
        k = np.array([weights[0], 0.0, weights[1]])
        return wb ** (1 - k) * (1.0 / corona) ** k
    wb_corona, wb_sky = (balance(w) for w in WHITE[mode])

    def color(x, wb=wb_corona):
        rgb = np.maximum((x * wb) @ M.T, 0.0)
        c = rgb / np.maximum(rgb @ LUMA, 1e-9)[..., None]
        return (1.0 + SATURATION * (c - 1.0)).astype(np.float32)
    out = color(cam)
    q = int(3.2 * moon_r)                                # nothing but the mean colour beyond
    y0, y1 = max(int(ci) - q, 0), int(ci) + q
    x0, x1 = max(int(cj) - q, 0), int(cj) + q
    box = np.s_[y0:y1, x0:x1]
    rb, a = r[box], out[box]
    for r0, r1, sig in ((1.10, 1.25, 1.0), (1.25, 1.6, 3.0), (1.6, 2.2, 8.0)):
        t = np.clip((rb - r0) / (r1 - r0), 0, 1)[..., None]
        a = a * (1 - t) + color(_smooth(cam[box], valid[box], sig)) * t
    mean = color(corona[None])[0]
    t = np.clip((rb - 1.6) / 1.4, 0, 1)[..., None]
    out[:] = mean
    out[box] = a * (1 - t) + mean * t
    out[~valid] = mean
    return out, color(sky[None], wb_sky)[0]


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(v):
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)


def colorize(gray, corona, sky, midtones=1.0, floor=FLOOR, fit=False, hole=None):
    """Colour the display image `gray` ([0, 1], sRGB-encoded): sky of level `floor` everywhere, plus
    what is above it in the colours `corona`.

    fit: a golden surface reaches the limit of the red channel at about half the luminance of a
    white one, so its highlights would burn. The broad brightness (blurred by FIT_SIGMA px, not
    across the moon `hole`) is compressed smoothly until it fits; faint parts keep their
    brightness, and the fine structure on top keeps its full contrast everywhere."""
    gray = np.clip(gray, 0, 1) ** midtones
    if fit:
        top = FIT_MARGIN * float(srgb_encode(1.0 / corona[0, 0].max()))   # corner: mean corona colour
        m = (~hole).astype(np.float32)
        base = gaussian_filter(gray * m, FIT_SIGMA) / np.maximum(gaussian_filter(m, FIT_SIGMA), 1e-3)
        gray = gray - base + base / (1 + base ** FIT_P * (top ** -FIT_P - 1)) ** (1 / FIT_P)
        gray = np.where(hole, 0.0, gray)
    Y = srgb_decode(floor + (1 - floor) * np.clip(gray, 0, 1))[..., None].astype(np.float32)
    Y_sky = np.float32(srgb_decode(np.float64(floor)))
    rgb = sky * Y_sky + corona * (Y - Y_sky)
    # strongly coloured and bright (prominences) does not fit into sRGB: darken a bit...
    top = np.maximum(rgb.max(-1, keepdims=True), 1.0) ** GAMUT_DARKEN
    rgb, Y = rgb / top, Y / top
    # ...and fade towards gray just enough for every channel to fit
    d = rgb - Y
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(d > 0, (1 - Y) / d, np.where(d < 0, -Y / d, np.inf)).min(-1, keepdims=True)
    return srgb_encode(np.clip(Y + np.clip(k, 0, 1) * d, 0, 1)).astype(np.float32)


def apply_tone_curves(rgb, mode):
    """The hand-made curves of TONE_CURVES on an sRGB image in [0, 1]; unchanged for other modes."""
    if mode not in TONE_CURVES:
        return rgb
    out = np.empty_like(rgb)
    for c, y in enumerate(TONE_CURVES[mode]):
        out[..., c] = PchipInterpolator(TONE_CURVE_X, y)(rgb[..., c] * 255.0) / 255.0
    return np.clip(out, 0.0, 1.0)


def base_mode(mode):
    """The look a glow mode is built on ("dusk_glow_soft" -> "dusk"); other modes unchanged."""
    return mode.split("_glow_")[0]


def _blur_coarse(a, sigma, step):
    """Gaussian blur of a large image, computed on a grid coarser by `step`."""
    H, W = a.shape
    b = np.pad(a, ((0, -H % step), (0, -W % step)), mode="edge")
    b = b.reshape(b.shape[0] // step, step, -1, step).mean((1, 3))
    b = gaussian_filter(b, sigma / step, mode="nearest")
    ij = np.meshgrid((np.arange(H) + 0.5) / step - 0.5, (np.arange(W) + 0.5) / step - 0.5, indexing="ij")
    return map_coordinates(b, ij, order=1, mode="nearest").astype(np.float32)


def add_glow(rgb, radiance, hole, ci, cj, moon_r, mode):
    """Make the finished sRGB image `rgb` ([0, 1]) look like light instead of paint.

    The processing evens out the brightness of the corona to show its structure, and an evenly
    bright surface looks painted. Added here, in linear light and on top of the sky:
      falloff   part of the true brightness: (smoothed radiance)^falloff, with a lower limit so
                that far streamers keep their reach;
      bloom     light spilling over the surroundings (three scales), faintly over the moon too;
      exposure  a film-like shoulder per channel: the brightest gold turns pale, not flat.
    Fine structure gets a little extra contrast because the glow softens it. Prominences are held
    back so that they stay pink. Other modes are returned unchanged."""
    if mode not in GLOWS:
        return rgb
    falloff, bloom, exposure = GLOWS[mode]
    MOON, REACH, DETAIL, SAT = 0.15, 0.6, 1.25, 1.12
    luma = LUMA.astype(np.float32)
    r = np.hypot(np.arange(rgb.shape[0], dtype=np.float32)[:, None] - ci,
                 np.arange(rgb.shape[1], dtype=np.float32)[None] - cj) / moon_r
    far = (r > 8.0) & (r < 8.6) & ~hole
    assert far.any(), "frame too small to measure the sky at 8 moon radii"
    lin = srgb_decode(rgb).astype(np.float32)
    sky = np.median(lin[far], axis=0)
    light = np.maximum(lin - sky, 0)
    del lin
    m = (~hole).astype(np.float32)
    rad = np.where(hole, 0, radiance).astype(np.float32)
    B = _blur_coarse(rad, 24, 8) / np.maximum(_blur_coarse(m, 24, 8), 0.02)
    B = np.maximum(B - np.median(rad[far]), 1e-4)

    ratio = light[..., 0] / np.maximum(light[..., 1], 1e-4)          # red / green: 1.9 corona, > 3 hydrogen
    prom = gaussian_filter((np.clip(ratio - 2.4, 0, 1) * (B > 0.8) * ~hole).astype(np.float32), 1.0)[..., None]
    gain = (REACH ** 4 + np.minimum(B ** falloff, 6) ** 4) ** 0.25
    L = light @ luma
    base = _blur_coarse(L * m, 14, 4) / np.maximum(_blur_coarse(m, 14, 4), 0.05)
    gain = gain * np.clip(1 + (DETAIL - 1) * (L - base) / np.maximum(base, 0.004), 0.4, 1.8) * m
    S = light * gain[..., None]
    Y = (S @ luma)[..., None]
    S = np.maximum(Y + SAT * (S - Y), 0) * (1 - 0.62 * prom)
    src = S * (1 - 0.7 * prom)
    glow = np.zeros_like(S)
    for sigma, share, step in ((10, 0.35, 4), (40, 0.35, 8), (160, 0.30, 8)):
        for c in range(3):
            glow[..., c] += share * _blur_coarse(src[..., c], sigma, step)
    glow *= np.where(hole, MOON, 1.0)[..., None].astype(np.float32) * (1 - 0.5 * prom)
    out = sky + (1 - np.exp(-exposure * (S + bloom * glow))) * (1 - sky)
    return np.clip(srgb_encode(out), 0, 1).astype(np.float32)
