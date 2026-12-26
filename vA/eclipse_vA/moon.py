"""Find the moon in every light: the center and radius of its disk, in pixels.

The moon is a dark disk in front of the bright corona. For each light:
  1. On a tiny copy of the image, find the point whose surrounding circle has the
     strongest step from dark inside to bright outside. That is the center, within a few
     tens of pixels.
  2. Split the image into 360 one-degree sectors around that center. In each sector, the
     moon's edge is where brightness rises fastest away from the center.
  3. Put circles through random triplets of edge points. Good triplets agree on the center,
     triplets with a wrong edge point scatter. Average the tightest cluster of centers.
  4. Repeat 2 and 3 from the improved center.

Lights with the same exposure time must give the same radius, so the radius tells whether the
moon was found well. Between exposure times it differs a little: the longer the exposure, the
more the bright corona spills over the moon's edge. Where radii are wrong or disagree, the
moons are rejected and replaced using the others: during the eclipse, the moon moves across the
image along a straight line at constant speed.

Positions are (i, j) = (row, column).
"""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from scipy.cluster.hierarchy import fcluster, linkage

from eclipse_vA.flatcal import cuda_device
from eclipse_vA.lightprep import load_light

# The triplets are random; a fixed seed makes reruns give the same result. We use our own
# generator, because the pyexiftool package reseeds the global one.
SEED = 24601
# Step 1: longer side of the tiny copy, and the smallest moon radius to try in it.
TINY_SIZE = 256
TINY_MIN_RADIUS = 3
# Steps 2 and 3. With 360 sectors, sector numbers that differ by n are n degrees apart.
N_SECTORS = 360
N_TRIPLETS = 1024
# Points of a triplet are at least this far apart; close ones define a circle poorly.
MIN_TRIPLET_DEGREES = 30
# The tightest cluster with at least this many centers is the answer.
N_CLUSTER = 256
# How many times steps 2 and 3 run in total.
REFINE_ITERATIONS = 3
# Lights of one exposure time must agree on the radius: this is the largest std allowed.
MAX_RADIUS_STD_PX = 1.0
# Largest difference from the radius at the last accepted exposure time, as a fraction of it.
MAX_RADIUS_DIFF_FRAC = 0.01
# An exposure time needs at least this many lights, and this many good moons to be accepted.
MIN_GROUP_SIZE = 3


def _circle_kernel(radius, device):
    """A 1 px wide circle of ones."""
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    dist = torch.sqrt(x[:, None] ** 2 + x[None, :] ** 2)
    return (torch.abs(dist - radius) < 0.5).float()[None, None]


def _approx_center(img):
    """Step 1: (i, j) of the center."""
    H, W = img.shape
    scale = TINY_SIZE / max(H, W)
    h, w = round(H * scale), round(W * scale)
    tiny = F.interpolate(img[None, None], size=(h, w), mode="bilinear", align_corners=False)

    # sums[k] = for every pixel, the sum of brightness along a circle around it.
    radii = range(TINY_MIN_RADIUS, min(h, w) // 2 - 2)
    sums = [F.conv2d(tiny, _circle_kernel(r, img.device), padding=r)[0, 0] for r in radii]
    steps = [outer - inner for inner, outer in zip(sums, sums[2:])]     # radii r and r + 2
    best = torch.stack(steps).amax(dim=0).argmax().item()
    i, j = best // w, best % w
    return round((i + 0.5) * (H / h) - 0.5), round((j + 0.5) * (W / w) - 0.5)


def _edge_points(img, center_i, center_j):
    """Step 2: one (i, j) edge point per sector, in the order of the sectors."""
    H, W = img.shape
    dev = img.device
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=dev)
    grad_x = F.conv2d(img[None, None], sobel_x[None, None], padding=1)[0, 0]
    grad_y = F.conv2d(img[None, None], sobel_x.T[None, None], padding=1)[0, 0]

    # How fast brightness rises in the direction away from the center.
    dy = torch.arange(H, device=dev, dtype=torch.float32).view(-1, 1) - center_i
    dx = torch.arange(W, device=dev, dtype=torch.float32).view(1, -1) - center_j
    dist = torch.sqrt(dx * dx + dy * dy).clamp(min=1e-6)
    rise = (grad_x * (dx / dist) + grad_y * (dy / dist)).reshape(-1)

    angle = torch.atan2(dy, dx)
    sector = torch.floor((angle + math.pi) / (2 * math.pi) * N_SECTORS).long() % N_SECTORS
    sector = sector.reshape(-1)

    # The pixel with the largest rise in each sector.
    # In principle, its optimized version of
    # for s in range(360):
    #     of all pixels in sector s, take the one with the largest rise
    largest = torch.full((N_SECTORS,), -math.inf, device=dev)
    largest = largest.scatter_reduce(0, sector, rise, "amax")
    assert torch.isfinite(largest).all(), "a sector has no pixels, or the image has NaN/inf"
    hits = torch.nonzero(rise == largest[sector])[:, 0]
    pixel = torch.full((N_SECTORS,), H * W, device=dev)             # more than any index
    pixel = pixel.scatter_reduce(0, sector[hits], hits, "amin")     # the first one on a tie
    return [(p // W, p % W) for p in pixel.tolist()]


def _random_triplet(rng):
    """Three sector numbers, at least MIN_TRIPLET_DEGREES apart from each other."""
    available = set(range(N_SECTORS))
    triplet = []
    for _ in range(3):
        s = rng.sample(list(available), 1)[0]
        triplet.append(s)
        available -= {(s + d) % N_SECTORS
                      for d in range(-MIN_TRIPLET_DEGREES + 1, MIN_TRIPLET_DEGREES)}
    return triplet


def _circle_through(p1, p2, p3):
    """(center_i, center_j, radius), or None if the points lie on a line."""
    (i1, j1), (i2, j2), (i3, j3) = p1, p2, p3
    det = 2.0 * (j1 * (i2 - i3) + j2 * (i3 - i1) + j3 * (i1 - i2))
    if abs(det) < 1e-10:
        return None
    s1, s2, s3 = j1 * j1 + i1 * i1, j2 * j2 + i2 * i2, j3 * j3 + i3 * i3
    ci = (s1 * (j3 - j2) + s2 * (j1 - j3) + s3 * (j2 - j1)) / det
    cj = (s1 * (i2 - i3) + s2 * (i3 - i1) + s3 * (i1 - i2)) / det
    radius = sum(math.hypot(i - ci, j - cj) for i, j in (p1, p2, p3)) / 3.0
    return ci, cj, radius


def _fit_circle(points, max_radius, rng):
    """Step 3: (i, j, radius) of the circle that the triplets of `points` agree on best."""
    circles = []
    while len(circles) < N_TRIPLETS:
        circle = _circle_through(*(points[s] for s in _random_triplet(rng)))
        # A huge circle means that the points are almost on a line.
        if circle is not None and circle[2] <= max_radius:
            circles.append(circle)
    centers = np.array([c[:2] for c in circles], dtype=np.float32)
    radii = np.array([c[2] for c in circles])

    # The tree lists merges of clusters from the tightest: [.., .., diameter, number of centers].
    # Cut it at the first merge that is big enough.
    tree = linkage(centers, method="complete")
    diameter = tree[tree[:, 3] >= N_CLUSTER][0, 2]
    labels = fcluster(tree, diameter, criterion="distance")
    cluster = labels == np.argmax(np.bincount(labels))
    ci, cj = centers[cluster, 0].mean(), centers[cluster, 1].mean()
    return float(ci), float(cj), float(radii[cluster].mean())


def find_moon(img, center_i, center_j, rng):
    """(i, j, radius) of the moon, starting from an approximate center."""
    for _ in range(REFINE_ITERATIONS):
        points = _edge_points(img, center_i, center_j)
        center_i, center_j, radius = _fit_circle(points, float(max(img.shape)), rng)
    return center_i, center_j, radius


def _radii(group):
    return [ii.moon[2] for ii in group]


def _good_part(group, reference):
    """The lights of one exposure time whose moon was found well; may be empty.

    `reference` is the radius to expect."""
    def differs(radius):
        return abs(radius - reference) > MAX_RADIUS_DIFF_FRAC * reference

    # If the whole group is not good, try it without the lights that are far off.
    for part in (group, [ii for ii in group if not differs(ii.moon[2])]):
        if (len(part) >= MIN_GROUP_SIZE
                and np.std(_radii(part)) <= MAX_RADIUS_STD_PX
                and not differs(np.mean(_radii(part)))):
            return part
    return []


def _reject_bad_radii(exposure_groups):
    """Set `moon` to None in the lights where it was not found well."""
    times = sorted(exposure_groups)
    for t in times:
        n = len(exposure_groups[t])
        assert n >= MIN_GROUP_SIZE, f"need >= {MIN_GROUP_SIZE} lights at {t} s, got {n}"

    # The first reference comes from the shortest exposure time that agrees with itself.
    consistent = [t for t in times if np.std(_radii(exposure_groups[t])) <= MAX_RADIUS_STD_PX]
    assert consistent, "no exposure time has a consistent moon radius"
    reference = np.mean(_radii(exposure_groups[consistent[0]]))

    # The reference follows the accepted radii, because the radius changes slowly with the
    # exposure time (see the top of this file).
    for t in times:
        good = _good_part(exposure_groups[t], reference)
        if good:
            reference = np.mean(_radii(good))
        good_paths = {ii.path for ii in good}
        for ii in exposure_groups[t]:
            if ii.path not in good_paths:
                ii.moon = None


def _replace_rejected(exposure_groups):
    """Fill in the rejected moons, and set `moon_std_px` on every ImageInfo."""
    image_infos = [ii for group in exposure_groups.values() for ii in group]
    found = [ii for ii in image_infos if ii.moon is not None]

    # Position: fit the straight path of the moon. Time is counted from the first light;
    # timestamps themselves are so large that the fit would lose precision.
    t0 = min(ii.timestamp for ii in image_infos)
    seconds = [ii.timestamp - t0 for ii in found]
    line_i = np.polyfit(seconds, [ii.moon[0] for ii in found], 1)
    line_j = np.polyfit(seconds, [ii.moon[1] for ii in found], 1)

    def on_path(ii):
        t = ii.timestamp - t0
        return float(np.polyval(line_i, t)), float(np.polyval(line_j, t))

    off_path = np.array([np.subtract(ii.moon[:2], on_path(ii)) for ii in found])
    path_std = float(off_path.std(axis=0).max())      # the worse of i and j
    print(f"moon: {len(image_infos) - len(found)} of {len(image_infos)} replaced, "
          f"the others are {path_std:.2f} px (std) off a straight path")

    # Radius: the mean of the good ones at the same exposure time, else at the previous one,
    # else at the first one that has any.
    times = sorted(exposure_groups)
    good_radii = {t: _radii([ii for ii in exposure_groups[t] if ii.moon is not None])
                  for t in times}
    mean_radius = next(np.mean(good_radii[t]) for t in times if good_radii[t])
    for t in times:
        if good_radii[t]:
            mean_radius = np.mean(good_radii[t])
        for ii in exposure_groups[t]:
            if ii.moon is None:
                ii.moon = (*on_path(ii), float(mean_radius))
                ii.moon_std_px = path_std
            else:
                # The true radius is the same within an exposure time, so its scatter is pure
                # measurement error. Distance from the path is not: the mount may have moved.
                ii.moon_std_px = float(np.std(good_radii[t]))


def detect_moons(exposure_groups, lights_dir):
    """Set `moon` and `moon_std_px` on every ImageInfo."""
    device = cuda_device()
    rng = random.Random(SEED)
    image_infos = [ii for group in exposure_groups.values() for ii in group]
    for ii in tqdm.tqdm(image_infos, desc="find moon"):
        img = torch.from_numpy(load_light(lights_dir, ii, "corrected")).to(device)
        ii.moon = find_moon(img, *_approx_center(img), rng)

    for t in sorted(exposure_groups):
        radii = _radii(exposure_groups[t])
        print(f"  exposure_time={t:.5f}s  moon radius mean={np.mean(radii):.2f} "
              f"std={np.std(radii):.2f}")

    _reject_bad_radii(exposure_groups)
    _replace_rejected(exposure_groups)
