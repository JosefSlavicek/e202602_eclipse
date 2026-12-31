"""Pictures and plots for the notebook (pipeline.ipynb). The pipeline does not need this file.

Pictures are scaled down and saved inside the notebook, as JPEGs or, if animated, as a PNG. A light
is one photo of the eclipse, positions are (i, j) = (row, column).
"""

import io
import random

import matplotlib.pyplot as plt
import numpy as np
import rawpy
import torch
from IPython.display import Image as NotebookImage, display
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from eclipse_vA.contrast import reduce_contrast
from eclipse_vA.evening import even_out
from eclipse_vA.flatcal import cuda_device
from eclipse_vA.inputs import decode_nef_linear, enumerate_frames, get_info_from_exif
from eclipse_vA.lightprep import load_light
from eclipse_vA.looks import _camera_to_srgb, _scene_colors, _to_srgb
from eclipse_vA.merge import NO_DATA
from eclipse_vA.moon import (
    N_TRIPLETS, SEED, _approx_center, _circle_through, _edge_points, _random_triplet,
)
from eclipse_vA.moon_edge import DIMMING_DISTANCES_PX
from eclipse_vA.sharpen import TILE_PX, WaveFilter, _kept_part, _tile_window
from eclipse_vA.squares import distance_from, load_squares

# Layout of `show`: space between the pictures, and height of a title.
GAP_PX = 8
TITLE_PX = 26
# Pictures that show most of the corona reach this many pixels to each side of the moon's center.
WIDE_CROP = 1300


# --- general


def pick(image_infos, exposure_time):
    """The first light whose exposure time is the closest to this one, in seconds."""
    return min(image_infos, key=lambda ii: abs(ii.exposure_time - exposure_time))


def exposure_name(seconds):
    """For example "1/500 s" or "0.4 s"."""
    return f"{seconds:.2g} s" if seconds > 0.3 else f"1/{1 / seconds:.0f} s"


def on_screen(linear, white):
    """Linear brightness as a screen needs it, 0 .. 1. `white` and everything above it is white."""
    return _to_srgb(np.clip(linear / white, 0, 1))


def crop(img, center, half):
    """The square of an image that reaches `half` pixels to each side of `center`."""
    i, j = int(center[0]), int(center[1])
    return img[i - half:i + half, j - half:j + half]


def _to_pil(img):
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).convert("RGB")


def show(images, titles=None, columns=None, width=1200):
    """Show pictures of the same shape in a table.

    images:   list of (H, W) or (H, W, 3) arrays with values 0 .. 1, or of PIL images
    titles:   list of str, written above the pictures
    columns:  int, pictures in a row; all in one row if not given
    width:    int, of the whole table in pixels
    """
    images = [_to_pil(img) for img in images]
    columns = columns or len(images)
    rows = -(-len(images) // columns)
    w = (width - GAP_PX * (columns - 1)) // columns
    h = round(w * images[0].height / images[0].width)
    above = TITLE_PX if titles else 0

    table = Image.new("RGB", (width, rows * (h + above + GAP_PX) - GAP_PX), "white")
    draw = ImageDraw.Draw(table)
    for n, img in enumerate(images):
        x, y = n % columns * (w + GAP_PX), n // columns * (h + above + GAP_PX)
        # Tiny crops are enlarged without smoothing, to show their real pixels.
        method = Image.Resampling.NEAREST if w > 3 * img.width else Image.Resampling.LANCZOS
        table.paste(img.resize((w, h), method), (x, y + above))
        if titles:
            draw.text((x + 2, y + 4), titles[n], fill="black", font=ImageFont.load_default(15))
    data = io.BytesIO()
    table.save(data, "JPEG", quality=88)
    display(NotebookImage(data=data.getvalue(), format="jpeg"))


# --- the photos and their calibration


def camera_preview(ii):
    """The picture that the camera itself made of this photo, a PIL image."""
    with rawpy.imread(str(ii.path)) as raw:
        return Image.open(io.BytesIO(raw.extract_thumb().data))


def show_exposure_groups(exposure_groups):
    """One photo of each exposure time."""
    times = sorted(exposure_groups)
    show([camera_preview(exposure_groups[t][0]).resize((300, 200)) for t in times],
         [f"{exposure_name(t)}, {len(exposure_groups[t])} photos" for t in times], columns=8)


def show_dark_model(dark_dir, dark_model):
    """The dark signal of a normal and of a hot pixel, and a map of the dark signal."""
    # The hottest pixels are extreme cases, so take the 100th one. And as a normal pixel, one 20 px
    # away from it.
    hot = np.unravel_index(dark_model.rate.argsort(axis=None)[-100], dark_model.rate.shape)
    pixels = {"a hot pixel": hot, "a normal pixel": (hot[0], hot[1] - 20)}

    # One dark of each exposure time is enough for the plot.
    by_time = {get_info_from_exif(path)[0]: path for path in enumerate_frames(dark_dir)}
    times = np.array(sorted(by_time))
    values = []
    for t in times:
        dark = decode_nef_linear(by_time[t])
        values.append([dark[pixel] for pixel in pixels.values()])
    values = np.array(values)

    _, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    for n, (name, pixel) in enumerate(pixels.items()):
        left.plot(times, values[:, n], "o", color=f"C{n}", label=f"{name}, measured")
        left.plot(times, dark_model.bias[pixel] + dark_model.rate[pixel] * times, color=f"C{n}",
                  label=f"{name}, fitted line")
    left.set(xlabel="exposure time [s]", ylabel="dark signal (white is 1)")
    left.legend()
    picture = right.imshow(crop(dark_model.rate, hot, 100), vmin=0, vmax=1e-3, cmap="inferno")
    right.set(title="dark signal per second, 200 x 200 pixels", xticks=[], yticks=[])
    plt.colorbar(picture)
    plt.show()


def show_flat_effect(flat_dir, image_infos, dark_model, flat_model, center):
    """The mean of similar flats, and of the longest lights, before and after the correction.

    Only a small square around `center`."""
    def mean_of(paths, exposure_time):
        mean = dark_model.repair(np.mean([decode_nef_linear(path) for path in paths], axis=0))
        return mean - dark_model.bias - dark_model.rate * exposure_time

    def details(img):
        """Only the fine structures. Black and white are 1.2 % below and above the surroundings."""
        part = crop(img, center, 300)
        part = gaussian_filter(part, 1.0) / gaussian_filter(part, 20.0) - 1
        part = part[100:-100, 100:-100]         # the blurs are not reliable at the border
        return 0.5 + part / 0.024

    # Flats of about 1/100 s are dim enough to be corrected.
    flat_times = {path: get_info_from_exif(path)[0] for path in enumerate_frames(flat_dir)}
    flat_time = min(flat_times.values(), key=lambda t: abs(t - 0.01))
    flat = mean_of([path for path, t in flat_times.items() if t == flat_time], flat_time)
    # In the longest lights, the dim outer corona is seen best.
    light_time = max(ii.exposure_time for ii in image_infos)
    light = mean_of([ii.path for ii in image_infos if ii.exposure_time == light_time], light_time)
    show([details(img) for img in
          (flat, flat_model.apply_masked(flat), light, flat_model.apply_masked(light))],
         ["flat", "flat, corrected", "eclipse", "eclipse, corrected"])


def show_prepared_light(ii, lights_dir):
    """The three arrays that are saved for each light, around the moon."""
    height, width = ii.height, ii.width
    corrected, overburn, weight = (
        crop(load_light(lights_dir, ii, name), (height / 2, width / 2), 1000)
        for name in ("corrected", "overburn", "weight"))
    show([on_screen(corrected, 0.5), overburn.astype(float), weight],
         [f"corrected ({exposure_name(ii.exposure_time)})", "overburn", "weight"])


# --- where the moon and the corona are


def show_moon_search(ii, lights_dir):
    """The edge points of one light, and the centers of circles through random triplets of them."""
    img = torch.from_numpy(load_light(lights_dir, ii, "corrected")).to(cuda_device())
    points = _edge_points(img, *_approx_center(img))
    rng = random.Random(SEED)
    circles = [_circle_through(*(points[s] for s in _random_triplet(rng)))
               for _ in range(N_TRIPLETS)]
    centers = np.array([circle[:2] for circle in circles if circle is not None])
    points = np.array(points)

    _, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5))
    left.imshow(on_screen(img.cpu().numpy(), 0.3), cmap="gray")
    left.plot(points[:, 1], points[:, 0], ".", color="red", markersize=3)
    i, j, radius = ii.moon
    left.set(xlim=(j - 1.4 * radius, j + 1.4 * radius), ylim=(i + 1.4 * radius, i - 1.4 * radius),
             title="edge points", xticks=[], yticks=[])
    right.plot(centers[:, 1] - j, centers[:, 0] - i, ".", markersize=3)
    right.plot(0, 0, "+", color="red", markersize=20, label="result")
    right.set(xlim=(-15, 15), ylim=(15, -15), aspect="equal", xlabel="px", ylabel="px",
              title="centers of the circles")
    right.legend()
    plt.show()


def plot_moon_path(image_infos):
    """Position of the moon in each light over time."""
    seconds = np.array([ii.timestamp for ii in image_infos])
    _, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for n, (ax, name) in enumerate(zip(axes, ("row", "column"))):
        ax.plot(seconds - seconds.min(), [ii.moon[n] for ii in image_infos], ".")
        ax.set(xlabel="time [s]", ylabel=f"{name} of the moon's center [px]")
    plt.show()


def animate_alignment(image_infos, lights_dir):
    """Aligned lights one after another: the corona stands still, the moon moves."""
    # Medium exposure times, which show the inner corona and the prominences well.
    lights = sorted((ii for ii in image_infos if 0.002 < ii.exposure_time < 0.015),
                    key=lambda ii: ii.timestamp)
    lights = [lights[n] for n in np.linspace(0, len(lights) - 1, 10).round().astype(int)]
    frames = []
    for ii, light in zip(lights, load_squares(lights, lights_dir)):
        brightness = light.moved(ii.shift, cuda_device())[0].cpu().numpy()
        # White is 60, in brightness per second. The power shows bright and dim parts together.
        img = np.clip(crop(brightness, np.array(brightness.shape) / 2, 400) / 60, 0, 1) ** 0.4
        frame = _to_pil(img).convert("L").resize((480, 480), Image.Resampling.LANCZOS)
        ImageDraw.Draw(frame).text((8, 6), f"{ii.timestamp - lights[0].timestamp:.0f} s", fill=255,
                                   font=ImageFont.load_default(18))
        # Fewer gray values make the file a lot smaller.
        frames.append(frame.point(lambda value: value // 6 * 6))
    data = io.BytesIO()
    frames[0].save(data, "PNG", save_all=True, append_images=frames[1:], duration=350, loop=0)
    display(NotebookImage(data=data.getvalue(), format="png"))


def plot_gains(image_infos):
    """The gain of each light, over its exposure time and over time."""
    measured = [ii for ii in image_infos if not np.isnan(ii.gain)]
    gains = [ii.gain for ii in measured]
    seconds = np.array([ii.timestamp for ii in measured])
    _, (left, right) = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
    left.semilogx([ii.exposure_time for ii in measured], gains, ".")
    left.set(xlabel="exposure time [s]", ylabel="gain")
    right.plot(seconds - seconds.min(), gains, ".")
    right.set(xlabel="time [s]")
    plt.show()


def plot_edge_brightness(edge_brightness_profile):
    """How much of the corona's brightness is left next to the moon."""
    plt.figure(figsize=(6, 3.5))
    plt.plot(DIMMING_DISTANCES_PX, edge_brightness_profile, ".-")
    plt.xlabel("distance from the moon's edge [px]")
    plt.ylabel("brightness that is left")
    plt.show()


# --- the merged image


def plot_contributions(image_infos, lights_dir):
    """How much lights of different exposure times contribute at each distance from the moon."""
    limits = (1 / 100, 1 / 30, 1 / 10, 1 / 3)
    names = ("up to 1/100 s", "up to 1/30 s", "up to 1/10 s", "up to 1/3 s", "longer")
    # The distances are divided into rings of this width, in moon radii.
    step, n_rings = 0.02, 125
    totals = np.zeros((len(names), n_rings))
    for t in sorted({ii.exposure_time for ii in image_infos}):
        # All lights of an exposure time are nearly the same, so one of them is enough.
        group = [ii for ii in image_infos if ii.exposure_time == t]
        moon = group[0].moon
        weight, overburn = (
            torch.from_numpy(load_light(lights_dir, group[0], name)).to(cuda_device())
            for name in ("weight", "overburn"))
        ring = (distance_from(moon[:2], weight.shape, weight.device) / moon[2] / step).long()
        sums = torch.bincount(ring.flatten(), weights=(weight * ~overburn).double().flatten())
        n = np.searchsorted(limits, t)      # the first limit that is not below t
        totals[n] += len(group) * t * sums[:n_rings].cpu().numpy()
    shares = 100 * totals / totals.sum(axis=0)
    radii = (np.arange(n_rings) + 0.5) * step

    plt.figure(figsize=(9, 3.5))
    # Closer to the moon, merge.py also fades the weights to 0. That is not included here.
    shown = radii > 1.03
    plt.stackplot(radii[shown], shares[:, shown], labels=names)
    plt.xlabel("distance from the moon's center [moon radii]")
    plt.ylabel("share of the weight [%]")
    plt.margins(0)
    plt.legend(loc="center right", title="exposure time")
    plt.show()


# --- the gray image and its sharpening


def show_gray_steps(merged, rings, gray):
    """The merged image, and what the steps of make_gray do to it."""
    no_data = merged == NO_DATA
    evened, _, _, _ = even_out(merged, rings)
    reduced = reduce_contrast(evened, torch.from_numpy(no_data).to(evened.device), rings)
    log_img = np.log(np.where(no_data, np.nan, merged).clip(1e-6))
    low, high = np.nanpercentile(crop(log_img, rings.center, WIDE_CROP), (0.5, 99.9))
    images = [np.nan_to_num((log_img - low) / (high - low))]
    # These are ln(brightness) relative to the ring: black is -0.9 and white is 0.9.
    images += [np.where(no_data, 0, (x.cpu().numpy() + 0.9) / 1.8) for x in (evened, reduced)]
    show([crop(img, rings.center, WIDE_CROP) for img in (*images, gray)],
         ["logarithm of the merged image", "1. each ring evened out",
          "2. contrast along the rings reduced", "3. and 4. gray values"], columns=2)


def show_one_tile(corona, rings, center):
    """What the sharpening does to a single tile around `center`, for a blur of 2 px.

    The steps are those of WaveFilter.__call__ in sharpen.py."""
    device = rings.distance.device
    tile = crop(corona - gaussian_filter(corona, 2.0), center, TILE_PX // 2) * _tile_window()
    wave_filter = WaveFilter(device)
    amplitude = torch.fft.fftshift(torch.fft.fft2(torch.from_numpy(tile).to(device))).abs()
    strength = wave_filter._add_longer(amplitude)
    kept_part = _kept_part(*center, rings)
    kept = (strength - torch.quantile(strength, 1 - kept_part)).clamp(min=0)
    result = wave_filter(torch.from_numpy(tile).to(device), kept_part).cpu().numpy()

    def detail_picture(x):      # 0 is gray, black and white are 4 standard deviations away
        return 0.5 + x / (8 * x.std())

    def spectrum_picture(x):    # only the middle, further out there is just noise
        x = crop(x.cpu().numpy(), (TILE_PX / 2, TILE_PX / 2), 64)
        return (x / np.quantile(x, 0.995)) ** 0.5

    show([detail_picture(tile), spectrum_picture(amplitude), spectrum_picture(strength),
          spectrum_picture(kept), detail_picture(result)],
         ["original minus blurred", "its spectrum", "medians added",
          f"threshold subtracted, {100 * kept_part:.1f}% left", "inverse FFT"], width=1500)


# --- colors


def show_colors(colors, merged, rings, nef_path):
    """The merged color image, and the colors that are taken from it, without their brightness."""
    white_balance, matrix = _camera_to_srgb(nef_path)
    rgb = np.maximum((colors * white_balance) @ matrix.T, 0)
    radii = rings.distance.cpu().numpy() / rings.radius
    pure_colors, _, _ = _scene_colors(colors, merged == NO_DATA, rings, radii, nef_path)
    white = np.quantile(crop(rgb, rings.center, WIDE_CROP), 0.995)
    # All pure colors have a brightness of 1, but their red is higher. So white has to be, too.
    show([crop(img, rings.center, WIDE_CROP)
          for img in (on_screen(rgb, white), on_screen(pure_colors, 2.5))],
         ["merged in color", "only the colors, all equally bright"])
