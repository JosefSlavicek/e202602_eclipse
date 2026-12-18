"""Calibration mode "torch": forward model fitted by gradient optimization.

Same sample pixels as the Malik calibration (`calib.gather_samples`), different model:

    stored value  Z[k, m]  ~  f( E_m * t_k )

    E_m   trainable brightness of sample pixel m, kept as ln E_m (huge dynamic range)
    t_k   trainable effective shutter time of exposure group k:
          ln t_k = ln t_reported_k + d_k,  d_k ~ N(0, D_PRIOR_SIGMA)
    f     trainable response curve, near-identity and monotone by construction:
              f(x) = b + x * exp(h(ln x))
          with h'(y) = exp(q(y)) - 1 and q a short Legendre series on y = ln x in
          [Y_LO, Y_HI], so f'(x) = exp(h) * exp(q) > 0 always. h is pinned to 0 at
          x = X_ANCHOR (so f(x) ~ x there), and b is a global black-level offset.

Why the prior on d is not optional: with every t_k and the curve free, the transform
    E -> E^g, t -> t^g, f(x) -> f(x^(1/g))
predicts exactly the same stored values for any g, so the data alone cannot tell a
"bent" curve with one set of times from a straight curve with another set. The prior on
d (plus the offset b, which does not scale with t) is what selects g.

The residual lives where the noise lives -- in stored-value units -- and is divided by
a per-observation sigma from the shot/read noise model (stacked frames averaged, so
/ n_frames), plus a relative floor for registration/interpolation errors. A Huber
loss keeps outliers (limb, prominence edges) from dominating.

Everything runs in float64 (GPU if given): ~10^4 pixels, ~3*10^5 observations.
"""
from __future__ import annotations

import math

import numpy as np
import torch

# --- constants -------------------------------------------------------------------------
Z_HI = 0.60                 # gray values above this are unsafe: in the corona the G channel
                            # clips at gray ~0.63 (G ~1.6x R, ~3-4x B), compressing the gray
                            # mean long before gray itself reaches 1
MIN_SIGNAL_OBS = 2          # a pixel must have >= this many observations with Z > SIGNAL_Z
SIGNAL_Z = 0.01
Y_LO = math.log(1e-3)       # ln x range where the curve shape is modelled; below it f is
                            # linear -- under ~1e-3 a sample has no SNR to shape a curve with
Y_HI = math.log(Z_HI)       # curve shape modelled only where there is data
X_ANCHOR = 0.5              # h(ln X_ANCHOR) = 0  ->  f(x) ~ x around mid-range
N_LEGENDRE = 8              # q = sum_{j<N} a_j P_j
GRID = 1024
COEF_PRIOR_SIGMA = 0.10     # prior on each a_j (q is ln of the local slope d ln f / d ln x)
D_PRIOR_SIGMA = 0.01        # prior on ln shutter-time correction (1 %)
B_PRIOR_SIGMA = 1e-3        # prior on the black-level offset
REL_SIGMA_FLOOR = 0.003     # relative error floor: registration / interpolation
HUBER_DELTA = 3.0           # in units of sigma
LM_MAX_ITERS = 200
LM_LAMBDA0 = 1e-3
LM_REL_TOL = 1e-10
NOISE_CYCLES = 4
# stored-value bands for the measured noise scale (negative values = dark noise)
NOISE_BAND_EDGES = (-1.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0)
LUT_POINTS = 6000
Q_MAX = 3.0
LN_X_MAX = 5.0             # x = E*t far above saturation; only guards overflow


def _legendre_matrix(xi: np.ndarray, n: int) -> np.ndarray:
    P = np.zeros((xi.size, n), dtype=np.float64)
    P[:, 0] = 1.0
    if n > 1:
        P[:, 1] = xi
    for j in range(2, n):
        P[:, j] = ((2 * j - 1) * xi * P[:, j - 1] - (j - 1) * P[:, j - 2]) / j
    return P


class Curve:
    """h(y) on a fixed grid from the Legendre coefficients `a` (torch, differentiable)."""

    def __init__(self, n_legendre=N_LEGENDRE, grid=GRID, y_lo=Y_LO, y_hi=Y_HI,
                 x_anchor=X_ANCHOR, device=None):
        self.y_lo, self.y_hi = float(y_lo), float(y_hi)
        y = np.linspace(self.y_lo, self.y_hi, int(grid))
        xi = 2.0 * (y - self.y_lo) / (self.y_hi - self.y_lo) - 1.0
        self.y = torch.from_numpy(y).to(device)
        self.P = torch.from_numpy(_legendre_matrix(xi, int(n_legendre))).to(device)
        self.dy = float(y[1] - y[0])
        self.y_anchor = math.log(x_anchor)

    def table(self, a):
        """(h on grid, slope s = 1 + h' on grid)."""
        # bounded so a wild line-search trial cannot overflow; |q| <= Q_MAX is a slope
        # factor of e^+-Q_MAX, far outside anything a real sensor does
        q = Q_MAX * torch.tanh((self.P @ a) / Q_MAX)
        s = torch.exp(q)
        hp = s - 1.0
        H = torch.cat([hp.new_zeros(1),
                       torch.cumsum(0.5 * (hp[1:] + hp[:-1]) * self.dy, dim=0)])
        H = H - self._interp(H, torch.tensor(self.y_anchor, dtype=H.dtype, device=H.device))
        return H, s

    def _interp(self, tab, y):
        pos = torch.nan_to_num((y - self.y_lo) / self.dy, nan=0.0)
        n = tab.shape[0]
        i0 = torch.clamp(torch.floor(pos), 0, n - 2).long()
        frac = pos - i0.to(pos.dtype)
        return tab[i0] * (1.0 - frac) + tab[i0 + 1] * frac

    def h(self, a, y, table=None):
        H, s = self.table(a) if table is None else table
        yc = torch.clamp(y, self.y_lo, self.y_hi)
        inside = self._interp(H, yc)
        above = H[-1] + (s[-1] - 1.0) * (y - self.y_hi)
        below = H[0].expand_as(y)
        return torch.where(y > self.y_hi, above, torch.where(y < self.y_lo, below, inside))

    def f(self, a, b, x, table=None):
        """b + x * exp(h(ln x)); for x <= tiny the curve is linear with slope exp(h(Y_LO))."""
        tiny = math.exp(self.y_lo)
        y = torch.log(torch.clamp(x, min=tiny))
        return b + x * torch.exp(self.h(a, y, table))


def _huber(r, delta):
    a = torch.abs(r)
    return torch.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))


def _huber_psi_w(r, delta):
    """Huber derivative psi(r) and IRLS weight psi(r)/r."""
    a = torch.abs(r)
    w = torch.where(a <= delta, torch.ones_like(r), delta / a.clamp(min=1e-300))
    return w * r, w


def _band_index(z, edges):
    return torch.clamp(torch.bucketize(z, edges) - 1, 0, edges.numel() - 2)


def fit(V, valid, exposures, n_frames, *, gain, read_sigma, device=None, verbose=True):
    """Fit E, d, a, b. Returns a dict of numpy results + diagnostics.

    Solver: Levenberg-Marquardt on the robust (Huber, via IRLS weights) least squares,
    with the per-pixel ln E eliminated by a Schur complement -- the standard
    bundle-adjustment structure. Each observation depends on exactly one pixel (a 1x1
    block) plus the ~50 shared parameters (d, a, b), so every step is an exact
    Gauss-Newton step costing one dense ~50x50 solve. Then the noise scale per
    stored-value band is re-measured from the residuals and the fit repeated, so the
    weights reflect the real scatter, not just the shot/read model.
    """
    dev = torch.device("cpu") if device is None else torch.device(device)
    dt = torch.float64
    V = np.asarray(V, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    exposures = np.asarray(exposures, dtype=np.float64)
    n_frames = np.asarray(n_frames, dtype=np.float64)
    n_exp, M = V.shape
    assert exposures.shape == (n_exp,) and n_frames.shape == (n_exp,)

    used = valid & np.isfinite(V) & (V < Z_HI)
    signal = used & (V > SIGNAL_Z)
    keep = signal.sum(axis=0) >= MIN_SIGNAL_OBS
    used &= keep[None, :]
    n_pix = int(keep.sum())
    col = np.full(M, -1, dtype=np.int64)
    col[keep] = np.arange(n_pix)
    ke, me = np.nonzero(used)
    z = V[ke, me]
    n_obs = z.size
    print(f"calib[torch]: {n_exp} exposures, {n_pix}/{M} pixels kept, "
          f"{n_obs} observations (Z < {Z_HI})")

    # model sigma in stored-value units (shot + read, stack of n_frames averaged)
    var_model = (np.clip(z, 0.0, None) / gain + read_sigma ** 2) / n_frames[ke] \
        + (REL_SIGMA_FLOOR * np.clip(z, 0.0, None)) ** 2
    ln_t = np.log(exposures)

    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)
    z_t = T(z)
    sig_model = torch.sqrt(T(var_model))
    ke_t = torch.as_tensor(ke, device=dev)
    ce_t = torch.as_tensor(col[me], device=dev)
    lt_obs = T(ln_t)[ke_t]
    edges = T(NOISE_BAND_EDGES)
    band = _band_index(z_t, edges)
    kappa = torch.ones(edges.numel() - 1, dtype=dt, device=dev)   # per-band noise scale

    # init ln E: linear sensor, nominal times, SNR-weighted
    good = (z > SIGNAL_Z).astype(np.float64)
    w0 = good * z ** 2 / var_model
    num = np.zeros(n_pix); den = np.zeros(n_pix)
    np.add.at(num, col[me], w0 * (np.log(np.clip(z, 1e-12, None)) - ln_t[ke]))
    np.add.at(den, col[me], w0)
    u = T(num / np.maximum(den, 1e-300))

    J_ = N_LEGENDRE
    P = n_exp + J_ + 1                       # shared parameters: d (n_exp), a (J), b
    g_par = torch.zeros(P, dtype=dt, device=dev)
    prior_prec = torch.cat([
        torch.full((n_exp,), 1.0 / D_PRIOR_SIGMA ** 2, dtype=dt, device=dev),
        torch.full((J_,), 1.0 / COEF_PRIOR_SIGMA ** 2, dtype=dt, device=dev),
        torch.full((1,), 1.0 / B_PRIOR_SIGMA ** 2, dtype=dt, device=dev),
    ])
    curve = Curve(n_legendre=N_LEGENDRE, device=dev)

    def split(gp):
        return gp[:n_exp], gp[n_exp:n_exp + J_], gp[n_exp + J_]

    def loss_of(u_, gp_, sig):
        d, a, b = split(gp_)
        x = torch.exp(torch.clamp(u_[ce_t] + lt_obs + d[ke_t], max=LN_X_MAX))
        r = (curve.f(a, b, x) - z_t) / sig
        data = _huber(r, HUBER_DELTA).sum()
        prior = 0.5 * (prior_prec * gp_ ** 2).sum()
        return float(data + prior), float(data), float(prior), r

    def lm_step_system(u_, gp_, sig):
        """Gradient and Gauss-Newton blocks at (u_, gp_), assembled from per-block sums --
        never the dense (n_obs x P) Jacobian, so millions of observations stay cheap.

        Shared-parameter layout: [d (n_exp) | a (J) | b]. Per observation i (pixel c_i,
        exposure k_i): dr/du_c = dr/dd_k = Ju_i, dr/da = Ja_i (J,), dr/db = Jb_i.
        """
        d, a, b = split(gp_)
        x = torch.exp(torch.clamp(u_[ce_t] + lt_obs + d[ke_t], max=LN_X_MAX))
        table = curve.table(a)
        pred, fp = torch.func.jvp(lambda xx: curve.f(a, b, xx, table), (x,),
                                  (torch.ones_like(x),))
        r = (pred - z_t) / sig
        psi, w = _huber_psi_w(r, HUBER_DELTA)
        Ju = fp * x / sig
        Ja = torch.func.jacfwd(lambda aa: curve.f(aa, b, x))(a) / sig[:, None]   # (n_obs, J)
        Jb = 1.0 / sig
        wJu = w * Ju
        wJuJa = wJu[:, None] * Ja                                   # (n_obs, J)

        zeros = lambda *shape: torch.zeros(*shape, dtype=dt, device=dev)
        # pixel block
        gu = zeros(n_pix).index_add_(0, ce_t, psi * Ju)
        A = zeros(n_pix).index_add_(0, ce_t, wJu * Ju)
        # pixel x shared
        B = zeros(n_pix, P)
        B.view(-1).index_add_(0, ce_t * P + ke_t, wJu * Ju)        # (pixel, exposure) unique
        B[:, n_exp:n_exp + J_] = zeros(n_pix, J_).index_add_(0, ce_t, wJuJa)
        B[:, -1] = zeros(n_pix).index_add_(0, ce_t, wJu * Jb)
        # shared gradient
        gg = torch.cat([
            zeros(n_exp).index_add_(0, ke_t, psi * Ju),
            Ja.T @ psi,
            (psi * Jb).sum().reshape(1),
        ]) + prior_prec * gp_
        # shared x shared
        C = zeros(P, P)
        C[:n_exp, :n_exp] = torch.diag(zeros(n_exp).index_add_(0, ke_t, wJu * Ju))
        C_da = zeros(n_exp, J_).index_add_(0, ke_t, wJuJa)
        C[:n_exp, n_exp:n_exp + J_] = C_da
        C[n_exp:n_exp + J_, :n_exp] = C_da.T
        C_db = zeros(n_exp).index_add_(0, ke_t, wJu * Jb)
        C[:n_exp, -1] = C_db
        C[-1, :n_exp] = C_db
        C[n_exp:n_exp + J_, n_exp:n_exp + J_] = Ja.T @ (w[:, None] * Ja)
        C_ab = Ja.T @ (w * Jb)
        C[n_exp:n_exp + J_, -1] = C_ab
        C[-1, n_exp:n_exp + J_] = C_ab
        C[-1, -1] = (w * Jb * Jb).sum()
        C = C + torch.diag(prior_prec)
        return gu, A, B, gg, C

    def lm_solve(gu, A, B, gg, C, lam):
        A_l = A * (1.0 + lam) + 1e-12
        C_l = C + lam * torch.diag(torch.diagonal(C))
        BtAinv = (B / A_l[:, None]).T                              # (P, n_pix)
        S = C_l - BtAinv @ B
        rhs = -(gg - BtAinv @ gu)
        dg = torch.linalg.solve(S, rhs)
        du = -(gu + B @ dg) / A_l
        return du, dg

    history = []
    lam = LM_LAMBDA0
    for cycle in range(NOISE_CYCLES):
        sig = sig_model * kappa[band]
        loss, data, prior, _ = loss_of(u, g_par, sig)
        for it in range(LM_MAX_ITERS):
            gu, A, B, gg, C = lm_step_system(u, g_par, sig)
            accepted = False
            for _ in range(20):
                du, dg = lm_solve(gu, A, B, gg, C, lam)
                du = torch.clamp(du, -1.0, 1.0)
                u_new, g_new = u + du, g_par + dg
                new_loss, new_data, new_prior, _ = loss_of(u_new, g_new, sig)
                if math.isfinite(new_loss) and new_loss < loss:
                    accepted = True
                    break
                lam *= 10.0
            if not accepted:
                break
            rel = (loss - new_loss) / max(1.0, abs(loss))
            u, g_par, loss, data, prior = u_new, g_new, new_loss, new_data, new_prior
            lam = max(lam / 3.0, 1e-9)
            history.append(loss)
            if verbose and (it < 3 or it % 10 == 0):
                d, a, b = split(g_par)
                print(f"  cycle {cycle + 1} iter {it + 1:3d}: loss {loss:.4f} "
                      f"(data {data:.2f}, prior {prior:.2f}), lambda {lam:.1e}, "
                      f"b {float(b):+.2e}, d {float(d.min()):+.4f}..{float(d.max()):+.4f}")
            if rel < LM_REL_TOL:
                break
        if verbose:
            d, a, b = split(g_par)
            print(f"  cycle {cycle + 1} done after {it + 1} iters: loss {loss:.4f}, "
                  f"d {float(d.min()):+.4f}..{float(d.max()):+.4f}")
        # re-measure the noise scale per band: robust rms (MAD) of the normalized residual
        _, _, _, r = loss_of(u, g_par, sig)
        new = kappa.clone()
        for i in range(kappa.numel()):
            rb = r[band == i]
            if rb.numel() >= 50:
                mad = torch.median(torch.abs(rb - torch.median(rb)))
                new[i] = kappa[i] * max(float(1.4826 * mad), 1e-3)
        if verbose:
            print("  noise scale per band: " + ", ".join(
                f"[{NOISE_BAND_EDGES[i]:.3g},{NOISE_BAND_EDGES[i + 1]:.3g})x{float(new[i]):.2f}"
                for i in range(new.numel())))
        change = float(torch.max(torch.abs(torch.log(new / kappa))))
        kappa = new
        if change < 0.02:
            break

    sig = sig_model * kappa[band]
    loss, data, prior, r = loss_of(u, g_par, sig)
    d, a, b = split(g_par)
    with torch.no_grad():
        table = curve.table(a)
        x_lo = np.linspace(-0.05, 0.0, 200, endpoint=False)
        x_hi = np.logspace(math.log10(math.exp(Y_LO)) - 2.0, math.log10(4.0), LUT_POINTS)
        x_grid = np.concatenate([x_lo, x_hi])
        z_grid = curve.f(a, b, T(x_grid), table).cpu().numpy()
        assert np.all(np.diff(z_grid) > 0), "fitted curve is not strictly increasing"
        xs = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.03, 0.1, 0.3, 0.5, 0.7, 0.9])
        fs = curve.f(a, b, T(xs), table).cpu().numpy()

    resid = np.full(V.shape, np.nan)
    resid[ke, me] = r.cpu().numpy()
    sig_np = np.full(V.shape, np.nan)
    sig_np[ke, me] = sig.cpu().numpy()
    return {
        "lnE": u.cpu().numpy().copy(),
        "d": d.cpu().numpy().copy(),
        "a": a.cpu().numpy().copy(),
        "b": float(b),
        "used": used,
        "col": col,
        "resid": resid,                 # normalized residual (pred - Z) / sigma
        "sigma": sig_np,
        "kappa": kappa.cpu().numpy(),
        "lut_x": x_grid,
        "lut_z": z_grid,
        "curve_x": xs,
        "curve_f": fs,
        "history": history,
        "loss_data": data,
        "loss_prior": prior,
    }


def band_report(V, resid, used, edges=(-0.01, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9)):
    """rms and mean of normalized residuals per stored-value band."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = used & (V >= lo) & (V < hi)
        r = resid[sel]
        if r.size:
            out.append((lo, hi, int(r.size), float(np.sqrt(np.mean(r ** 2))), float(np.mean(r))))
    return out
