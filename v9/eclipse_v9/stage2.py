"""Stage 2: linear-in-time cross-exposure chain.

The across-exposure registration is a linear function of time:

  per exposure group, compute the within-exposure sky-motion statistics
    (translation velocity vector + rotation rate, per frame pair with |dt| > 5 s)
  drop the ~50% of groups with the highest std of each quantity (translation
    and rotation separately)
  the average sky velocity / rotation rate over the surviving groups is the
    \u201cknown\u201d sky motion (weighted by |delta-t| in the pair)
  every exposure group is anchored at one frame (the best-fit frame, stored in
    the stage-1 pickle with its capture timestamp); the group corresponds to that
    timestamp
  the cross-exposure chain = the transform aligning exposure k onto the reference
    grid = shift = v * (t_ref - t_k), rotation = r * (t_ref - t_k)

No full-res averages are built here; the merge builds its own per-exposure averages
from the stage-1 poses (which are already anchored per group).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

DT_MIN = 5.0  # pairs with |dt| <= this do not count toward the velocity estimate


def load(stage1_pkl: Path):
    """Load stage-1 pickle: (exposure_groups, reg, opt_results)."""
    with open(Path(stage1_pkl), "rb") as fd:
        exposure_groups = pickle.load(fd)
        reg = pickle.load(fd)
        opt_results = pickle.load(fd)
    return exposure_groups, reg, opt_results


def sky_motion_stats(exposure_groups, reg, dt_min=DT_MIN):
    """Per-exposure-group sky-motion stats from pruned within-exposure pairwise regs.

    Returns {exposure_time: dict(n_pairs, dt_total, mean_vx, mean_vy, std_v, mean_r, std_r, pairs)}.

    Sign conventions (both are the "sky's own motion", i.e. what the sky “went”
    between the two captures in the same time order as `dt = t_j - t_i`):
      translation velocity: vx = -reg_shift_i/dt, vy = -reg_shift_j/dt (px/s, image coords)
      rotation rate:        r  =  reg_rot_deg/dt (deg/s, the warp rotation convention)
    Note reg[i, j] is the warp that maps frame j onto frame i, so a later frame has
    reg = the transform that undoes the content shift between the two captures.
    """
    stats = {}
    for exp, group in exposure_groups.items():
        n = len(group)
        ts = np.array([ii.timestamp for ii in group], dtype=np.float64)
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                dt = ts[j] - ts[i]
                if dt <= dt_min:
                    continue
                key = (exp, i, j)
                if key not in reg:
                    continue
                dx, dy, rot = reg[key]
                pairs.append((dt, -dx / dt, -dy / dt, rot / dt))
        if not pairs:
            stats[exp] = {"n_pairs": 0, "dt_total": 0.0, "mean_vx": np.nan, "mean_vy": np.nan,
                          "std_v": np.nan, "mean_r": np.nan, "std_r": np.nan}
            continue
        dt = np.array([p[0] for p in pairs])
        vx = np.array([p[1] for p in pairs])
        vy = np.array([p[2] for p in pairs])
        r = np.array([p[3] for p in pairs])
        stats[exp] = {
            "n_pairs": len(pairs),
            "dt_total": float(dt.sum()),
            "mean_vx": float(vx.mean()),
            "mean_vy": float(vy.mean()),
            "std_v": float(np.sqrt(vx.std() ** 2 + vy.std() ** 2)),
            "mean_r": float(r.mean()),
            "std_r": float(r.std()),
            "pairs": pairs,
        }
    return stats


def filter_groups(stats):
    """Drop the worst 50% of groups by std (translation separately from rotation).

    Returns (translation_used, rotation_used, dropped_translation, dropped_rotation).
    A group is kept if it survives its filter; pairs in dropped groups are excluded
    from the velocity estimate but not from the pipeline.
    """
    def keep_half(key):
        vals = [(exp, s[key]) for exp, s in stats.items() if s["n_pairs"] > 0 and np.isfinite(s[key])]
        if not vals:
            return set(), set()
        vals.sort(key=lambda kv: kv[1])
        n = len(vals)
        n_keep = int(np.ceil(n / 2.0))
        kept = {exp for exp, _ in vals[:n_keep]}
        dropped = {exp for exp, _ in vals[n_keep:]}
        return kept, dropped

    translation_used, dropped_translation = keep_half("std_v")
    rotation_used, dropped_rotation = keep_half("std_r")
    return translation_used, rotation_used, dropped_translation, dropped_rotation


def average_velocities(stats, translation_used, rotation_used):
    """Average sky motion over surviving groups, weighted by |dt| of the pair.

    Returns (vx, vy, r_deg_per_s, details). The rotation rate here is the sky's own
    rotation rate (deg/s, in the warp convention): the content in a cleared frame
    rotated by r*dt between the two captures. The chains built in `build_direct_chains`
    apply this with the opposite sign (they align k's grid onto the reference grid).
    """
    # Translational: pairs from translation-surviving groups
    sum_dt, sum_vx, sum_vy, n_pairs = 0.0, 0.0, 0.0, 0
    for exp, s in stats.items():
        if exp not in translation_used:
            continue
        for dt, vx, vy, _r in s["pairs"]:
            sum_dt += dt
            sum_vx += dt * vx
            sum_vy += dt * vy
            n_pairs += 1
    vx, vy = (sum_vx / sum_dt if sum_dt > 0 else 0.0), (sum_vy / sum_dt if sum_dt > 0 else 0.0)

    # Rotational: pairs from rotation-surviving groups
    sum_dt, sum_r, n_pairs_r = 0.0, 0.0, 0
    for exp, s in stats.items():
        if exp not in rotation_used:
            continue
        for dt, _vx, _vy, r in s["pairs"]:
            sum_dt += dt
            sum_r += dt * r
            n_pairs_r += 1
    r_rate = (sum_r / sum_dt if sum_dt > 0 else 0.0)

    return (vx, vy, r_rate), {
        "n_pairs_translation": n_pairs,
        "dt_sum_translation": sum_dt,
        "n_pairs_rotation": n_pairs_r,
    }


def build_direct_chains(exposure_groups, opt_results, velocities, exposure_times_sorted, t_ref):
    """Direct per-exposure transform chain from the reference grid.

    Each exposure gets ONE rigid transform = shift = v * dt, rotation = -r * dt,
    where dt = t_ref_anchor - t_anchor (the time gap between the two groups' anchor
    timestamps) and the shift/rotation are chosen so that the transform moves exposure
    k's grid onto the reference grid.

    Sign conventions (see the derivation): sky content drifts with velocity v (px/s,
    image coordinates, y down) and rotates with rate r (deg/s, in the warp convention of
    `apply_transform_single`/`ref_to_source_grid`). The within-group poses pin the
    anchor frame of every group at identity, so all of this is relative to the two
    anchor frames. The reference grid is the reference exposure's anchor gauge.
    """
    vx, vy, r_rate = velocities
    ref_exp = t_ref
    assert ref_exp in opt_results, ref_exp
    t_ref_anchor = opt_results[ref_exp]["anchor_timestamp"]
    chains = {}
    for exp in exposure_times_sorted:
        if exp not in opt_results:
            continue
        if exp not in exposure_groups or len(exposure_groups[exp]) < 2:
            continue
        t_anchor = opt_results[exp]["anchor_timestamp"]
        dt = t_ref_anchor - t_anchor
        chains[exp] = (vx * dt, vy * dt, -r_rate * dt)
    return chains


def save_pickle(out_pkl: Path, direct_chains: dict, meta: dict) -> Path:
    out_pkl = Path(out_pkl)
    with open(out_pkl, "wb") as fd:
        pickle.dump(direct_chains, fd)
        pickle.dump(meta, fd)
    print(f"Saved {out_pkl} (direct_chains: {len(direct_chains)} exposures).")
    return out_pkl


def run(exposure_groups, reg, opt_results, exposure_times_sorted, t_ref):
    """Full stage 2: stats -> filter -> velocities -> direct chains. Returns (chains, meta)."""
    stats = sky_motion_stats(exposure_groups, reg)

    print("=== Stage 2: sky motion stats per exposure ===")
    hdr = "exposure    n_pairs  mean_vx    mean_vy    std_v    mean_r    std_r"
    print(hdr)
    print("-" * len(hdr))
    for exp in exposure_times_sorted:
        s = stats[exp]
        if s["n_pairs"] == 0:
            print(f"{exp:.6f}        0  (no pairs with |dt| > {DT_MIN:.0f} s)")
            continue
        print(f"{exp:.6f}  {s['n_pairs']:2d}     {s['mean_vx']:+.3f}  {s['mean_vy']:+.3f}  {s['std_v']:.3f}  {s['mean_r']:+.3f}  {s['std_r']:.3f}")

    translation_used, rotation_used, dropped_translation, dropped_rotation = filter_groups(stats)
    print(f"\nTranslation filter: kept {len(translation_used)} groups, dropped {len(dropped_translation)} "
          f"(worst std_v)")
    print(f"Rotation filter:      kept {len(rotation_used)} groups, dropped {len(dropped_rotation)} (worst std_r)")

    velocities, meta_v = average_velocities(stats, translation_used, rotation_used)
    print(f"\nAverage sky velocity: ({velocities[0]:+.3f}, {velocities[1]:+.3f}) px/s, rotation rate {velocities[2]:+.3f} deg/s")
    print(f"(translation pairs: {meta_v['n_pairs_translation']}, rotation pairs: {meta_v['n_pairs_rotation']})")

    direct_chains = build_direct_chains(exposure_groups, opt_results, velocities, exposure_times_sorted, t_ref)

    anchor_t = {exp: opt_results[exp]["anchor_timestamp"] for exp in exposure_times_sorted if exp in opt_results}
    meta = {
        "velocities": velocities,
        "translation_used": sorted(translation_used),
        "rotation_used": sorted(rotation_used),
        "dropped_translation": sorted(dropped_translation),
        "dropped_rotation": sorted(dropped_rotation),
        "anchor_timestamps": anchor_t,
        "dt_min": DT_MIN,
        "stats": stats,
    }
    return direct_chains, meta
