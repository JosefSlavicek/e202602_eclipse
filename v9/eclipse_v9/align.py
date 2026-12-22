"""Per-frame refinement needed to use pixels close to the moon (merge mode "per_frame").

During totality the moon crosses ~20 px of corona, so a pixel at the limb is hidden in some
frames and visible in others. Using it from the frames that do see it needs four things known
better than stages 0-2 give them; all four are measured here, from the frames themselves:

  shift  Residual misalignment of every frame against the merged corona (~1 px rms after stage 2),
         from band-passed coronal structure only; the moon is masked out.
  track  Where the moon is. The limb is re-fitted in every frame that shows it unsaturated
         (half-level crossing), moved to the reference grid with the refined pose, and a straight
         line in time is fitted. Scatter around that line is an independent check of `shift`,
         which never looks at the moon.
  gain   Brightness of every frame relative to the merge (sky transparency drifts by several %).
         Without it, places seen only by early or only by late frames would show steps.
  trans  Transmission vs distance to the limb: image blur mixes the dark moon into the first
         few px. Same curve for all exposures, so it can be divided out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from scipy.ndimage import map_coordinates

from eclipse_v9.warp import warp_to_ref

HALF_SIDE = 1100             # half size of the square around the moon used for the measurements
BANDS_PX = (3.0, 12.0)       # structure scales used for the alignment (Gaussian sigmas)
N_ITER = 4
LIMB_CLEAR_PX = 8.0          # beyond this distance from its limb a frame is uncontaminated
MIN_SIGNAL = 4e-4            # stored units; fainter pixels carry no alignment information
TRANS_D = np.arange(0.0, 12.01, 0.5)


@dataclass
class FrameAlignment:
    frames: list                         # (exposure, index in group)
    times: np.ndarray                    # s, from the first frame
    shift: np.ndarray                    # (n, 2) px, content moves by +shift on the reference grid
    moon: np.ndarray                     # (n, 2) moon centre on the reference grid (from the track)
    moon_r: float
    gain: np.ndarray                     # frame radiance / merged radiance
    trans: np.ndarray                    # transmission at limb distances TRANS_D
    stats: dict = field(default_factory=dict)


def frame_chain(ctx, exp, k, shift=(0.0, 0.0)):
    """Transform tuples (warp.ref_to_source_grid order) from the reference grid to one raw frame."""
    o = ctx.opt_results[exp]
    pose = (float(o["abs_xy"][k, 0]), float(o["abs_xy"][k, 1]),
            -math.degrees(float(o["abs_angle_t"][k])))
    cross = [] if exp == ctx.t_ref else [tuple(ctx.cross_reg[exp])]
    return [(float(shift[0]), float(shift[1]), 0.0)] + cross + [pose]


def point_to_ref(i, j, chain, H, W):
    """Where a raw-frame point lands on the reference grid (inverse of ref_to_source_grid)."""
    for si, sj, deg in reversed(chain):
        a = math.radians(-deg)
        di, dj = i - H / 2.0, j - W / 2.0
        i = di * math.cos(a) - dj * math.sin(a) + H / 2.0 + si
        j = di * math.sin(a) + dj * math.cos(a) + W / 2.0 + sj
    return i, j


def _blur(x, s):
    n = int(3.5 * s) + 1
    k = torch.exp(-0.5 * (torch.arange(-n, n + 1, device=x.device, dtype=x.dtype) / s) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x[None, None], (n, n, n, n), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(x, k.view(1, 1, -1, 1))[0, 0]


def _bandpass(x, m, s1, s2):
    """Difference of two mask-normalised Gaussians."""
    return (_blur(x * m, s1) / _blur(m, s1).clamp(min=1e-3)
            - _blur(x * m, s2) / _blur(m, s2).clamp(min=1e-3))


def _fit_limb(gray, usable, ci, cj, r):
    """Circle through the half-level crossings of the limb. Returns (ci, cj, r) or None if the
    limb is not visible unsaturated on enough of the circumference."""
    th = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    x = np.arange(len(th))
    M = np.stack([np.sin(th), np.cos(th), np.ones_like(th)], 1)
    half = int(r) + 40
    oi, oj = int(ci) - half, int(cj) - half
    s = np.s_[oi:oi + 2 * half + 1, oj:oj + 2 * half + 1]
    A, U = gray[s], usable[s].astype(np.float64)
    rad = np.arange(r - 12, r + 18, 0.25)
    p = np.array([ci, cj, r], dtype=np.float64)
    for _ in range(6):
        co = [p[0] + rad[:, None] * np.sin(th) - oi, p[1] + rad[:, None] * np.cos(th) - oj]
        P, V = map_coordinates(A, co, order=1), map_coordinates(U, co, order=1)
        lo = np.median(P[:16], 0)
        hi = np.median(P[(rad > p[2] + 5) & (rad < p[2] + 9)], 0)
        level = 0.5 * (lo + hi)
        k = np.argmax(P > level, 0)
        good = (k > 2) & (hi > lo + 1e-4) & (V[: np.searchsorted(rad, p[2] + 9)].min(0) > 0.999)
        if good.sum() < 300:
            return None
        P0, P1 = P[k - 1, x], P[k, x]
        re = rad[k - 1] + 0.25 * np.clip((level - P0) / np.where(P1 > P0, P1 - P0, 1), 0, 1)
        g = good
        for _ in range(4):
            sol = np.linalg.lstsq(M[g], re[g], rcond=None)[0]
            res = re - M @ sol
            g = good & (np.abs(res) < 3 * 1.48 * np.median(np.abs(res[g])))
        p = np.array([p[0] + sol[0], p[1] + sol[1], sol[2]])
        if abs(p[2] - r) > 8 or math.hypot(p[0] - ci, p[1] - cj) > 8:
            return None
    return p


def _robust_line(t, x, ok):
    g = ok.copy()
    for _ in range(4):
        f = np.polyfit(t[g], x[g], 1)
        res = x - np.polyval(f, t)
        g = ok & (np.abs(res) < 3.5 * 1.48 * np.median(np.abs(res[g])) + 1e-9)
    return np.polyval(f, t), float(res[g].std())


@torch.no_grad()
def refine_frames(ctx, source, exposures) -> FrameAlignment:
    """Measure shift, moon track, gain and limb transmission of every frame of `exposures`."""
    dev = ctx.device
    frames = [(e, k) for e in exposures for k in range(len(ctx.exposure_groups[e]))]
    infos = [ctx.exposure_groups[e][k] for e, k in frames]
    n = len(frames)
    H, W = int(infos[0].height), int(infos[0].width)
    t = np.array([ii.timestamp for ii in infos], dtype=np.float64)
    t -= t.min()
    te = np.array([source.effective_exposure(ii) for ii in infos])

    # rough moon (stage 0 detections); used for masking until the track is known
    det = np.array([point_to_ref(ii.moon[0], ii.moon[1], frame_chain(ctx, e, k), H, W)
                    for ii, (e, k) in zip(infos, frames)])
    moon_r = float(np.median([ii.moon[2] for ii in infos]))
    ci, cj = det.mean(0)
    q = int(min(HALF_SIDE, ci - 8, cj - 8, H - ci - 9, W - cj - 9))
    Y, X = int(ci) - q, int(cj) - q
    box = np.s_[Y:Y + 2 * q, X:X + 2 * q]
    gi = torch.arange(2 * q, device=dev, dtype=torch.float32).view(-1, 1) + Y
    gj = torch.arange(2 * q, device=dev, dtype=torch.float32).view(1, -1) + X
    rr = torch.hypot(gi - ci, gj - cj)

    def limb_dist(centre):
        return torch.hypot(gi - float(centre[0]), gj - float(centre[1])) - moon_r

    def load(f, shift):
        chain = frame_chain(ctx, *frames[f], shift)
        L, _v, u = source.load_radiance(infos[f], dev)
        w = source.load_weight(infos[f], dev)
        L, u, w = (warp_to_ref(a, chain, H, W, dev)[box] for a in (L, u.to(torch.float32), w))
        return L, u > 0.999, w

    def merged(shift, moon, gain, clear):
        num = torch.zeros((2 * q, 2 * q), device=dev, dtype=torch.float64)
        den = torch.zeros_like(num)
        for f in range(n):
            L, u, w = load(f, shift[f])
            a = (w * u * (limb_dist(moon[f]) > clear)).double() * te[f]
            num += a * L / gain[f]
            den += a
        return (num / den.clamp(min=1e-12)).to(torch.float32).clamp(min=1e-6), den > 0

    # --- shifts ----------------------------------------------------------------------------
    s1, s2 = BANDS_PX
    shift, one = np.zeros((n, 2)), np.ones(n)
    for it in range(N_ITER):
        ref, seen = merged(shift, det + shift, one, 6.0)
        lnref = torch.log(ref)
        new = shift.copy()
        for f in tqdm.tqdm(range(n), desc=f"Refine alignment {it + 1}/{N_ITER}", leave=False):
            L, u, _w = load(f, shift[f])
            d = limb_dist(det[f] + shift[f])
            m = (u & seen & (d > 5) & (ref * te[f] > MIN_SIGNAL)).to(torch.float32)
            rel = torch.where(m > 0, L / ref - 1, torch.zeros_like(L)).clamp(-3, 3)
            y = _bandpass(rel, m, s1, s2).double()
            di, dj = torch.gradient(_bandpass(lnref, m, s1, s2))
            core = (_blur(m, s2) > 0.98) & (m > 0) & (d > 5 + s2) & (rr < 3.3 * moon_r)
            if int(core.sum()) < 5000:
                continue                                   # nothing to align on: keep stage 2 pose
            A = torch.stack([-di, -dj], -1).double()
            w0 = (ref * te[f] * core).double()             # photon-noise weight of ln(brightness)
            w = w0
            for _ in range(4):
                N_ = torch.einsum("ij,ijk,ijl->kl", w, A, A)
                b = torch.einsum("ij,ijk,ij->k", w, A, y)
                sol = torch.linalg.solve(N_.cpu(), b.cpu()).to(dev)
                res = (y - A @ sol).abs()
                w = w0 * (res < 3 * torch.quantile(res[core][:4_000_000], 0.5))
            new[f] = shift[f] - sol.cpu().numpy()
        new -= new.mean(0)
        step = float(np.abs(new - shift).max())
        shift = new
        if step < 0.05:
            break

    # --- moon track ------------------------------------------------------------------------
    lim = np.full((n, 3), np.nan)
    for f, ii in enumerate(infos):
        p = _fit_limb(source.load_gray(ii, dev).cpu().numpy(),
                      ~source.load_overburn(ii, dev).cpu().numpy(), *map(float, ii.moon))
        if p is not None:
            i, j = point_to_ref(p[0], p[1], frame_chain(ctx, *frames[f], shift[f]), H, W)
            lim[f] = i, j, p[2]
    ok = np.isfinite(lim[:, 0])
    assert ok.sum() >= 10, f"only {ok.sum()} frames show an unsaturated moon limb"
    x = np.where(ok[:, None], lim, 0.0)
    (mi, sd_i), (mj, sd_j) = (_robust_line(t, x[:, d], ok) for d in (0, 1))
    moon = np.stack([mi, mj], 1)
    moon_r = float(np.median(lim[ok, 2]))
    old = [_robust_line(t, det[:, d], np.ones(n, bool))[1] for d in (0, 1)]

    # --- gain ------------------------------------------------------------------------------
    gain = one.copy()
    for _ in range(2):
        ref, seen = merged(shift, moon, gain, LIMB_CLEAR_PX)
        for f in range(n):
            L, u, w = load(f, shift[f])
            d = limb_dist(moon[f])
            m = u & seen & (w > 0.05) & (d > 12) & (rr < 2.1 * moon_r)
            if int(m.sum()) < 3000:
                m = u & seen & (w > 0.002) & (d > 12) & (rr < 1.35 * moon_r)
            if int(m.sum()) >= 3000:
                gain[f] = float(torch.quantile((L / ref)[m][:4_000_000], 0.5))
        gain /= gain.mean()

    # --- transmission next to the limb -------------------------------------------------------
    ref, seen = merged(shift, moon, gain, LIMB_CLEAR_PX)
    acc = [[] for _ in TRANS_D]
    for f in range(n):
        L, u, w = load(f, shift[f])
        d = limb_dist(moon[f])
        m = u & seen & (w > 1.5e-4) & (d > -0.25) & (d < TRANS_D[-1] + 0.25)
        k = ((d[m] / 0.5).round().long()).cpu().numpy()
        v = (L[m] / gain[f] / ref[m]).cpu().numpy()
        for b in np.unique(k):
            acc[b].append(v[k == b])
    trans = np.array([np.median(np.concatenate(a)) if a else np.nan for a in acc])
    assert np.isfinite(trans).all(), trans
    trans = np.minimum(np.maximum.accumulate(trans / np.median(trans[-6:])), 1.0)

    stats = dict(shift_rms=shift.std(0).tolist(), track_rms_before=old, track_rms=[sd_i, sd_j],
                 n_limb=int(ok.sum()), n=n)
    print(f"Refined alignment of {n} frames: shifts rms ({shift[:, 0].std():.2f}, "
          f"{shift[:, 1].std():.2f}) px")
    print(f"  moon off its straight track: ({old[0]:.2f}, {old[1]:.2f}) px rms before, "
          f"({sd_i:.2f}, {sd_j:.2f}) after ({ok.sum()} limb fits), radius {moon_r:.2f} px")
    print(f"  gain {gain.min():.3f}..{gain.max():.3f}; transmission at limb +1/2/3/4/6 px: "
          + "/".join(f"{np.interp(v, TRANS_D, trans):.2f}" for v in (1, 2, 3, 4, 6)))
    return FrameAlignment(frames, t, shift, moon, moon_r, gain, trans, stats)
