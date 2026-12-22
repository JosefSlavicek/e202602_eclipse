"""Radial normalization v2: per-ring log normalization + angular gradient compression.

Used by stage3.radial_normalize_display (radial_mode "v2", the default) in place of the
legacy `_radial_tone_map` + `_percentile_stretch` pair. Input is the display composite
(`composite_crop`, NO_DATA filled), the no-data mask and the fitted moon geometry; output is
the [0, 1] grayscale display with the moon disk blanked. Standalone: torch + numpy + scipy.

Why: the legacy ring mean + ±27° arc mean maps only a 4x brightness range around the local
mean (holes clip to black, the NW streamer to white) and the arc mean makes structures that
are not in the data (the bright "triangle" in the south coronal hole). This version keeps
the legacy's exact per-ring division (no concentric bands), subtracts the sky/scattered-light
glow, and compresses only the coarse angular contrast, so it cannot add fine structure.

Pipeline
  1. Glow model  G(r, theta) = w(r) * floor(r) * A(theta)
       floor(r): dark floor of each ring (0.5 % quantile of I / A), smooth in ln r
       A(theta): smooth angular factor of the glow (sky + scattered light), harmonics <= 2,
                 measured from sector floors at 3-6 R
       w(r):     ramps from 0 at glow_r[0] R to glow_w at glow_r[1] R. Near the limb the ring
                 floor is coronal hole, not glow, so nothing is subtracted there.
  2. y = ln(I - G) - c(r),  c(r) = ring median of ln(I - G)
       Removes the radial falloff with a function of r only (cannot create angular structure).
       sig(r) = ring median of (I - G) / ring median of I  (signal fraction, 1 near the sun).
       c(r) default (ring_mode="exact"): mean of each 0.5-px row of a polar grid, no smoothing,
       like the original's ring mean. The composite has faint ring-to-ring brightness
       variations (0.3 %, 46-229 px wavelengths); exact division removes them, a smoothed
       profile leaves them as soft concentric bands. Auxiliary profiles (soft floor, glow floor,
       signal fraction) are smooth. Beyond the radius where rings are still complete inside
       the frame, profiles are continued linearly in ln r (partial rings jump).
  3. Angular contrast compression (optional, `ac`), on polar rings up to 3.5 R:
       Pc = y smoothed 4 deg in theta and ~3 % in r (coarse field).
       phi = (1 + (|dPc/dtheta| / g0)^2)^(-(1-b)/2): small only at hole/streamer boundaries.
       Correction D = - integral of (1 - phi) * s * dPc/dtheta along the ring,
       s <= 1 per ring and sign so the ring closes exactly (no drift term).
       D is smooth in r and theta, so it cannot add fine structure; fine structure (rays,
       plumes, loops) keeps its full contrast, while the large hole-to-streamer step shrinks.
       After this, y is re-normalized with the ring profile (ring median back to 0).
  4. Display curve (ratio-like, k=1 is linear in brightness like the original mapping):
       u = (e^{k y} - e^{k x_lo(r)}) / (e^{k x_hi} - e^{k x_lo(r)}), soft toe/shoulder,
       x_lo(r) moves from x_lo (near the sun) towards bp_top as sig(r)^bp falls, so far out,
       where the ring median is background, the background maps to black.
       Finally multiplied by sig(r)^fade_gamma (gentle natural fade of the outer corona).
  5. Floor decay (`floor_decay`): step 3 lifts the dark floor of the rings into a bump at
       1.3-2.5 R. The 1 % quantile of each ring is pulled down to the lower convex hull of its
       radial profile (starts at the limb value, never rises, rejoins at ~3 R) with a smooth
       monotone remap per ring; the ring median and everything brighter are unchanged.

Steps 1, 2, 4, 5 are functions of r only or per-ring monotone maps: they cannot create angular
structure. Step 3 only adds a smooth field; the coarse slope keeps its sign (0 < 1-(1-phi)s),
so coarse angular reversals stay near zero (no 'triangle'). At fine scale, a real dip that
sits on a compressed slope can become a small local minimum.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter


@dataclass
class RadialV2Params:
    glow_w: float = 0.9                    # fraction of the ring floor subtracted far out
    glow_r: tuple = (1.2, 4.0)             # glow subtraction ramps in between these radii (R)
    eps: float = 0.02                      # positive floor for I - G, fraction of ring median
    ac: dict | None = field(default_factory=lambda: dict(g0=0.015, b=0.3))   # None = off
    x_lo: float = -0.8                     # black point near the sun (ln units below ring median)
    x_hi: float = 0.8                      # white point (ln units above ring median)
    k: float = 1.0                         # 1 = linear in brightness, 0 = linear in log
    soft: float = 0.08                     # softness of toe and shoulder
    bp: float = 1.0                        # black point follows sig(r)^bp
    bp_top: float = 0.1                    # black point far out
    fade_gamma: float = 0.5                # display multiplied by sig(r)^fade_gamma
    ring_mode: str = "exact"               # "smooth": Savitzky-Golay profile; "exact": per 0.5-px
                                           # polar row statistic like the original (no smoothing)
    ring_stat: str = "mean"                # "exact" mode: "mean" or "median" per row
    ring_sigma_px: float = 0.0             # "exact" mode: optional Gaussian smoothing in r (px)
    floor_sigma: float = 0.06              # smoothing of the glow floor profile (ln r units)
    sig_sigma: float = 0.04                # extra smoothing of ln sig(r) (ln r units), 0 = off
    floor_decay: bool = True               # step 5: make the dark floor of the rings decay with r
    floor_q: float = 0.01                  # ring quantile that defines the dark floor
    floor_decay_sigma: float = 0.02        # smoothing of the floor / median profiles (ln r units)
    floor_knee: float = 0.3                # softness of the remap where it joins identity (median)


# ----------------------------------------------------------------------------- ring statistics
def ring_quantiles(V, Rpx, valid, qs, bin_w=1.0):
    """Quantiles of V on rings of width bin_w px. Returns (r_centres, Q[len(qs), nb])."""
    b = (Rpx / bin_w).long()
    nb = int(b.max()) + 1
    v, bb = V[valid], b[valid]
    o = torch.argsort(v)
    v, bb = v[o], bb[o]
    o = torch.argsort(bb, stable=True)
    v, bb = v[o], bb[o]
    counts = torch.bincount(bb, minlength=nb)
    starts = torch.cumsum(counts, 0) - counts
    Q = []
    for q in qs:
        idx = (starts + (q * (counts - 1).clamp(min=0).float()).round().long()).clamp(max=v.numel() - 1)
        Q.append(torch.where(counts > 0, v[idx], torch.full_like(v[idx], float("nan"))))
    rc = (torch.arange(nb, device=V.device, dtype=torch.float32) + 0.5) * bin_w
    return rc.cpu().numpy(), torch.stack(Q).cpu().numpy()


def smooth_profile_logr(rc, y, sigma_lnr, r_min):
    """Smooth y(r) with a Gaussian in ln r. sigma_lnr scalar, or (s_near, s_far, r_near, r_far):
    light smoothing near the limb (steep, curved profile) blended into strong smoothing outside."""
    ok = np.isfinite(y) & (rc >= r_min)
    u = np.log(rc[ok])
    du = 0.002
    ug = np.arange(u[0], u[-1] + du, du)
    yg = np.interp(ug, u, y[ok])
    if np.isscalar(sigma_lnr):
        yg = gaussian_filter1d(yg, sigma_lnr / du, mode="nearest")
    else:
        s_n, s_f, r_n, r_f = sigma_lnr
        a = gaussian_filter1d(yg, max(s_n / du, 0.5), mode="nearest")
        b = gaussian_filter1d(yg, s_f / du, mode="nearest")
        t = np.clip((ug - np.log(r_n)) / (np.log(r_f) - np.log(r_n)), 0, 1)
        yg = a * (1 - t) + b * t
    r0 = rc[ok][0]
    return lambda r: np.interp(np.log(np.clip(r, r0, None)), ug, yg)


def sg_profile_logr(rc, y, win_lnr, r_min, order=3):
    """Savitzky-Golay smoothing in ln r: removes bin-to-bin noise, keeps the curvature of the
    steep profile near the limb (a Gaussian would bias it and leave a dark/bright limb ring)."""
    ok = np.isfinite(y) & (rc >= r_min)
    u = np.log(rc[ok])
    du = 0.002
    ug = np.arange(u[0], u[-1] + du, du)
    yg = np.interp(ug, u, y[ok])
    n = int(round(win_lnr / du)) | 1
    yg = savgol_filter(yg, n, order, mode="interp")
    r0 = rc[ok][0]
    return lambda r: np.interp(np.log(np.clip(r, r0, None)), ug, yg)


def extend_logr(f, r_x, fit_from=0.8):
    """Continue profile f linearly in ln r beyond r_x (slope fitted on [fit_from * r_x, r_x]).
    Rings beyond r_x are cut by the frame edges; their statistics come from a few sides only
    and jump where a side leaves the frame."""
    if r_x is None:
        return f
    rr = np.linspace(fit_from * r_x, r_x, 50)
    slope, icpt = np.polyfit(np.log(rr), f(rr), 1)
    f_x = f(np.array([r_x]))[0]

    def g(r):
        r = np.asarray(r, dtype=np.float64)
        return np.where(r <= r_x, f(np.minimum(r, r_x)), f_x + slope * (np.log(np.maximum(r, r_x)) - np.log(r_x)))
    return g


def full_ring_radius(Rpx, valid, moon_r, min_cov=0.97):
    """Largest radius up to which (almost) every ring is complete inside the valid area."""
    b = Rpx.long()
    nb = int(b.max()) + 1
    cnt = torch.bincount(b[valid], minlength=nb).float().cpu().numpy()
    rc = np.arange(nb) + 0.5
    cov = cnt / (2 * np.pi * rc)
    bad = np.nonzero((rc > moon_r + 10) & (cov < min_cov))[0]
    return float(rc[bad[0]]) if len(bad) else None


def ring_profile_exact(V, valid, ci, cj, moon_r, r_x, stat="median", sigma_px=0.0, dr=0.5):
    """Per-radius ring statistic on a polar grid with 0.5 px rows (as the original's ring mean):
    every ring-to-ring brightness difference is divided out exactly. Beyond r_x: linear in ln r."""
    r_lo = moon_r + 2.0
    r_hi = (r_x if r_x is not None else float(torch.sqrt(torch.tensor(float(valid.shape[0] ** 2 + valid.shape[1] ** 2))))) + 4.0
    P, r = _polar_sample(V, ci, cj, r_lo, r_hi, dr)
    Mv, _ = _polar_sample(valid.float(), ci, cj, r_lo, r_hi, dr)
    P = torch.where(Mv > 0.999, P, torch.full_like(P, float("nan")))
    del Mv
    prof = torch.nanmedian(P, 1).values if stat == "median" else torch.nanmean(P, 1)
    del P
    rc, prof = r.cpu().numpy(), prof.cpu().numpy()
    ok = np.isfinite(prof)
    rc, prof = rc[ok], prof[ok]
    if sigma_px > 0:
        prof = gaussian_filter1d(prof, sigma_px / dr, mode="nearest")
    # rows closer to the limb would mix in masked pixels: continue the profile linearly inwards
    near = rc < rc[0] + 10
    slope = np.polyfit(rc[near], prof[near], 1)[0]
    f = lambda rr: np.interp(rr, rc, prof) + slope * np.minimum(np.maximum(rr, moon_r - 4) - rc[0], 0)
    return extend_logr(f, r_x)


def ring_profile(V, Rpx, valid, moon_r, sg_win=0.04, sigma=(0.006, 0.03, 1.15, 2.0), r_x=None):
    """Smooth ring median of V as a callable f(r). Pass 1: Savitzky-Golay on the 1-px ring medians.
    Pass 2: ring medians of the residual V - f1 (flat, so no sub-pixel bias) Gaussian-smoothed."""
    rc, Q = ring_quantiles(V, Rpx, valid, [0.5])
    f1 = sg_profile_logr(rc, Q[0], sg_win, moon_r + 2)
    rc2, Q2 = ring_quantiles(V - profile_to_map(f1, Rpx), Rpx, valid, [0.5])
    s_n, s_f, r_n, r_f = sigma
    f2 = smooth_profile_logr(rc2, Q2[0], (s_n, s_f, r_n * moon_r, r_f * moon_r), moon_r + 2)
    return extend_logr(lambda r: f1(r) + f2(r), r_x)


def profile_to_map(f, Rpx):
    grid = np.arange(0, float(Rpx.max()) + 2, 0.25)
    tab = torch.from_numpy(f(grid).astype(np.float32)).to(Rpx.device)
    idx = Rpx / 0.25
    i0 = idx.floor().long().clamp(max=len(grid) - 2)
    t = idx - i0
    return tab[i0] * (1 - t) + tab[i0 + 1] * t


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def angular_glow_factor(I, Rpx, TH, valid, moon_r, n_sect=36, kmax=2, r_lo=3.0, r_hi=6.0, q=0.02):
    edges = np.exp(np.linspace(np.log(r_lo), np.log(r_hi), 7)) * moon_r
    s = ((TH + np.pi) / (2 * np.pi) * n_sect).long().clamp(max=n_sect - 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = valid & (Rpx >= a) & (Rpx < b)
        if int(m.sum()) < 100 * n_sect:
            continue
        vv, ss = I[m], s[m]
        vals = np.array([float(torch.quantile(vv[ss == kk][:8_000_000], q)) for kk in range(n_sect)])
        rows.append(np.log(vals) - np.median(np.log(vals)))
    lv = np.median(np.array(rows), axis=0)
    th = -np.pi + (np.arange(n_sect) + 0.5) * 2 * np.pi / n_sect
    X = np.stack([np.ones_like(th)] + [f(kk * th) for kk in range(1, kmax + 1) for f in (np.cos, np.sin)], 1)
    coef = np.linalg.lstsq(X, lv, rcond=None)[0]

    def A(theta):
        out = torch.zeros_like(theta)
        for kk in range(1, kmax + 1):
            out = out + coef[2 * kk - 1] * torch.cos(kk * theta) + coef[2 * kk] * torch.sin(kk * theta)
        return torch.exp(out)
    return A


def fill_moon(x, Rpx, TH, moon_r, band=(0.0, 6.0), n_th=1440):
    """Inside the disk (r <= moon_r): copy the angular profile of a thin ring just outside.
    Every pixel outside the disk is real data and is kept (prominences reach the last pixel)."""
    s = ((TH + np.pi) / (2 * np.pi) * n_th).long().clamp(max=n_th - 1)
    ring = (Rpx > moon_r + band[0]) & (Rpx < moon_r + band[1])
    # weighted bincount on CUDA is not deterministic (the pipeline runs with
    # torch.use_deterministic_algorithms); the ring is small, so sum it on the CPU
    si, xi = s[ring].cpu().numpy(), x[ring].double().cpu().numpy()
    prof = np.bincount(si, weights=xi, minlength=n_th) / np.maximum(np.bincount(si, minlength=n_th), 1)
    prof = torch.from_numpy(prof.astype(np.float32)).to(x.device)
    prof = (torch.roll(prof, 1) + 2 * prof + torch.roll(prof, -1)) / 4
    inside = Rpx <= moon_r
    x = x.clone()
    x[inside] = prof[s[inside]]
    return x


# ----------------------------------------------------------------------------- angular compression
def _polar_sample(img, ci, cj, r_lo, r_hi, dr=0.5):
    dev = img.device
    H, W = img.shape
    r = torch.arange(r_lo, r_hi + 1e-6, dr, device=dev, dtype=torch.float32)
    n_theta = int(math.ceil(2 * math.pi * r_hi / dr / 8)) * 8
    th = -math.pi + (torch.arange(n_theta, device=dev, dtype=torch.float32) + 0.5) * 2 * math.pi / n_theta
    ii = ci + r.view(-1, 1) * torch.sin(th).view(1, -1)
    jj = cj + r.view(-1, 1) * torch.cos(th).view(1, -1)
    grid = torch.stack([2 * jj / (W - 1) - 1, 2 * ii / (H - 1) - 1], -1)[None]
    P = F.grid_sample(img[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
    return P, r


def _polar_to_cart(P, r, Rpx, TH):
    n_theta = P.shape[1]
    dr = float(r[1] - r[0])
    fy = (Rpx - float(r[0])) / dr
    fx = (TH + math.pi) / (2 * math.pi) * n_theta - 0.5 + 1
    Pp = torch.cat([P[:, -1:], P, P[:, :1]], 1)
    Hp, Wp = Pp.shape
    grid = torch.stack([2 * fx / (Wp - 1) - 1, 2 * fy / (Hp - 1) - 1], -1)[None]
    return F.grid_sample(Pp[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]


def _blur_theta(P, sigma_cols):
    n = P.shape[1]
    idx = torch.arange(n, device=P.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (torch.minimum(idx, n - idx) / sigma_cols) ** 2)
    g = g / g.sum()
    return torch.fft.irfft(torch.fft.rfft(P, dim=1) * torch.fft.rfft(g)[None], n=n, dim=1)


def _blur_r(P, sigma_rows):
    rr = int(3 * sigma_rows) + 1
    t = torch.arange(-rr, rr + 1, device=P.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma_rows) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    return F.conv1d(F.pad(P.t()[:, None], (rr, rr), mode="replicate"), k)[:, 0].t()


def angular_compress(y, ci, cj, moon_r, Rpx, TH, sigma_deg=4.0, sigma_r_frac=0.03, g0=0.015, b=0.3,
                     r_max_R=3.5, r_fade_R=(3.0, 3.5), dr=0.5, offset_sigma_px=10.0, r_in_px=-3.0,
                     coarse=True):
    """Sign-preserving compression of large-scale angular contrast (see module docstring).
    New slope = dy * (1 - (1 - phi) * s), s in [0, 1] per ring and sign: exact ring closure that
    touches only the compressed part, so the per-ring closure cannot add concentric ripple."""
    # start inside the (filled) moon so the correction is continuous through the limb
    r_lo, r_hi = moon_r + r_in_px, r_max_R * moon_r
    P, r = _polar_sample(y, ci, cj, r_lo, r_hi, dr)
    n_theta = P.shape[1]
    deg_per_col = 360.0 / n_theta
    Pc = _blur_r(_blur_theta(P, sigma_deg / deg_per_col), sigma_r_frac * float(r.mean()) / dr)
    gc = (torch.roll(Pc, -1, 1) - torch.roll(Pc, 1, 1)) / (2 * deg_per_col)      # ln units / degree
    phi = (1 + (gc.abs() / g0) ** 2) ** (-(1 - b) / 2)
    t = ((r / moon_r - r_fade_R[0]) / (r_fade_R[1] - r_fade_R[0])).clamp(0, 1).view(-1, 1)
    phi = phi * (1 - t) + t
    # coarse=True: compress only the slope of the smooth field Pc; the correction is then smooth
    # in r and theta (no ring-to-ring ripple) and fine structure keeps its full contrast.
    # coarse=False: compress the full slope (exact sign preservation, but fine structure that
    # changes with r leaks into the ring integral as concentric arcs).
    dP = torch.roll(Pc if coarse else P, -1, 1) - (Pc if coarse else P)
    cmp = (1 - 0.5 * (phi + torch.roll(phi, -1, 1))) * dP                         # removed slope
    a_p = cmp.clamp(min=0).sum(1, keepdim=True)
    a_n = (-cmp).clamp(min=0).sum(1, keepdim=True)
    s_p = (a_n / a_p.clamp(min=1e-12)).clamp(max=1.0)
    s_n = (a_p / a_n.clamp(min=1e-12)).clamp(max=1.0)
    gD = -cmp * torch.where(dP > 0, s_p, s_n)
    D = torch.roll(torch.cumsum(gD, 1), 1, 1)
    D[:, 0] = 0
    off = D.mean(1, keepdim=True)
    off = _blur_r(off.expand(-1, 8).contiguous(), offset_sigma_px / dr)[:, :1]
    D = D - off
    Dc = _polar_to_cart(D, r, Rpx, TH)
    inside = (Rpx >= r_lo) & (Rpx <= r_hi)
    return y + torch.where(inside, Dc, torch.zeros_like(Dc))


# ----------------------------------------------------------------------------- floor decay
def lower_hull(x, y):
    """Lower convex hull of the samples (x, y), evaluated at x."""
    h = []
    for i in range(len(x)):
        while len(h) > 1 and ((y[h[-1]] - y[h[-2]]) * (x[i] - x[h[-2]])
                              >= (y[i] - y[h[-2]]) * (x[h[-1]] - x[h[-2]])):
            h.pop()
        h.append(i)
    return np.interp(x, x[h], y[h])


def decay_floor(d, Rpx, valid, moon_r, r_x, p, bin_w=2.0, r_end_R=4.5):
    """Remove the 1.3-2.5 R bump of the ring floor that the angular compression leaves.

    F(r) = floor_q quantile of each ring, m(r) = ring median. Target T(r) = lower convex hull of
    F: it starts at the original limb value, never rises, and rejoins F tangentially (~3 R).
    Each ring is remapped by d -> d - (F - T) h((m - d) / (m - F)), h(0) = h'(0) = 0, h(1) = 1:
    floor -> target, median and brighter unchanged. The remap is monotone in d, so it cannot
    reverse an angular gradient; its coefficients are smooth in r, so it adds no rings."""
    rc, Q = ring_quantiles(d, Rpx, valid, [p.floor_q, 0.5], bin_w=bin_w)
    r_end = r_end_R * moon_r if r_x is None else min(r_end_R * moon_r, r_x)
    ok = np.isfinite(Q).all(0) & (rc > moon_r + 3) & (rc < r_end)
    rc, Q = rc[ok], Q[:, ok]
    F_s, m_s = [smooth_profile_logr(rc, q, p.floor_decay_sigma, moon_r)(rc) for q in Q]
    T_s = lower_hull(rc, F_s)
    i_min = int(np.argmin(T_s))
    T_s[i_min:] = F_s[i_min:]              # past its minimum the hull would turn up: keep F
    shift = F_s - T_s
    s_map = profile_to_map(lambda r: np.interp(r, rc, shift, right=0.0), Rpx)
    F_map = profile_to_map(lambda r: np.interp(r, rc, F_s), Rpx)
    m_map = profile_to_map(lambda r: np.interp(r, rc, m_s), Rpx)
    x = ((m_map - d) / (m_map - F_map).clamp(min=1e-4)).clamp(min=0)
    c = p.floor_knee
    return (d - s_map * x * x * (1 + c) / (x + c)).clamp(0, 1)


# ----------------------------------------------------------------------------- main
@torch.no_grad()
def radial_normalize_v2(composite, no_data, ci, cj, moon_r, p: RadialV2Params = None, device="cuda",
                        parts: dict | None = None):
    """composite: (H, W) float32 display composite; no_data: bool mask or None.
    Returns (H, W) float32 display in [0, 1], moon disk (r <= moon_r) blanked.
    parts: optional dict, receives intermediate log images y0 (before) / y1 (after compression)."""
    p = p or RadialV2Params()
    I = torch.from_numpy(np.ascontiguousarray(composite, dtype=np.float32)).to(device)
    H, W = I.shape
    ii = torch.arange(H, device=device, dtype=torch.float32).view(-1, 1)
    jj = torch.arange(W, device=device, dtype=torch.float32).view(1, -1)
    Rpx = torch.sqrt((ii - ci) ** 2 + (jj - cj) ** 2)
    TH = torch.atan2(ii - ci, jj - cj)
    valid = Rpx > moon_r + 2
    if no_data is not None:
        valid &= ~torch.from_numpy(no_data).to(device)

    # 1. glow model
    A = angular_glow_factor(I, Rpx, TH, valid, moon_r)
    Amap = A(TH)
    r_full = full_ring_radius(Rpx, valid, moon_r)
    r_x = None if r_full is None else 0.97 * r_full
    def rprof_smooth(V):
        return ring_profile(V, Rpx, valid, moon_r, r_x=r_x)

    def rprof(V):
        """Profile the image is divided by: exact per row (like the original) or smooth."""
        if p.ring_mode == "exact":
            return ring_profile_exact(V, valid, ci, cj, moon_r, r_x, p.ring_stat, p.ring_sigma_px)
        return rprof_smooth(V)
    # M only sets the soft floor and the signal fraction: always smooth
    lnM = rprof_smooth(torch.log(I.clamp(min=1e-12)))
    rcf, Qf = ring_quantiles(I / Amap, Rpx, valid, [0.005])
    lnFl = extend_logr(smooth_profile_logr(rcf, np.log(Qf[0]), p.floor_sigma, moon_r + 2), r_x)
    r_a, r_b = p.glow_r[0] * moon_r, p.glow_r[1] * moon_r

    def lnG(r):
        w = p.glow_w * smoothstep((np.log(np.maximum(r, 1.0)) - math.log(r_a)) / math.log(r_b / r_a))
        return lnFl(r) + np.log(np.maximum(w, 1e-12))
    M = torch.exp(profile_to_map(lnM, Rpx))
    G = torch.exp(profile_to_map(lnG, Rpx)) * Amap
    del Amap

    # 2. per-ring log normalization of the glow-subtracted signal
    fl = p.eps * M
    lnE = torch.log(fl * F.softplus((I - G) / fl).clamp(min=1e-3))
    del G, I
    c = rprof(lnE)
    cmap = profile_to_map(c, Rpx)
    y = fill_moon((lnE - cmap).clamp(-6, 6), Rpx, TH, moon_r)
    # signal fraction from smooth profiles: it scales the display and moves the black point,
    # so any ring-to-ring wiggle in it would print as rings
    if p.ring_mode == "exact" or p.sig_sigma > 0:
        cs = rprof_smooth(lnE)
        if p.sig_sigma > 0:      # ln sig(r) on a grid, smoothed in ln r
            rg = np.arange(moon_r + 2, float(Rpx.max()) + 2, 0.5)
            ls = np.minimum(cs(rg) - lnM(rg), 0.0)
            ls = smooth_profile_logr(rg, ls, p.sig_sigma, moon_r + 2)
            sig = torch.exp(profile_to_map(ls, Rpx)).clamp(max=1.0)
        else:
            sig = (torch.exp(profile_to_map(cs, Rpx)) / M).clamp(max=1.0)
    else:
        sig = (torch.exp(cmap) / M).clamp(max=1.0)
    del lnE, cmap, M
    if parts is not None:
        parts["y0"] = y.cpu().numpy()

    # 3. angular gradient compression
    if p.ac:
        y = angular_compress(y, ci, cj, moon_r, Rpx, TH, **p.ac)
        y = y - profile_to_map(rprof(y), Rpx)   # ring median back to 0
    if parts is not None:
        parts["y1"] = y.cpu().numpy()

    # 4. display curve, radius-dependent black point, gentle fade
    t = sig ** p.bp
    x_lo = p.x_lo * t + p.bp_top * (1 - t)
    if abs(p.k) < 1e-6:
        u = (y - x_lo) / (p.x_hi - x_lo)
    else:
        a = torch.exp(p.k * x_lo)
        u = (torch.exp(p.k * y) - a) / (math.exp(p.k * p.x_hi) - a)
    kk = 1.0 / p.soft
    d = ((F.softplus(kk * u) - F.softplus(kk * (u - 1))) / kk).clamp(0, 1) * sig ** p.fade_gamma

    # 5. dark floor decays monotonically with r
    if p.floor_decay:
        d = decay_floor(d, Rpx, valid, moon_r, r_x, p)
    d[Rpx <= moon_r] = 0.0
    return d.cpu().numpy().astype(np.float32)
