"""Stage 3: walking motion over stones at different heights, with foot yaw and obstacles.

Differences to the flat walking motion of stages 1 and 2:
  - the ZMP reference lies at the centre of the sole of the stance foot, not at the foot point,
  - the centre of mass keeps its height z_c above the stance foot: its height follows the
    terrain with the same quintic transfer that moves the ZMP in double support,
  - the pelvis turns with the feet (mean yaw of both feet),
  - the swing foot follows a lift profile that clears every stone edge and obstacle under its
    path with a given clearance; the clearance is checked at the four sole corners,
  - the ZMP is also evaluated with the vertical motion of the centre of mass,
        p = x - (z - z_s) x_ddot / (z_ddot + g),
    where z_s is the height of the stance surface, to show the error of the constant-height model.
"""
from dataclasses import dataclass, field

import numpy as np

from .walking import G, Gait, _smooth, zmp_tracking


@dataclass
class WalkingMotion3D:
    t: np.ndarray
    com: np.ndarray            # (T, 3)
    zmp_ref: np.ndarray        # (T, 2)
    zmp: np.ndarray            # (T, 2) ZMP of the constant-height model
    zmp_3d: np.ndarray         # (T, 2) ZMP with the vertical CoM motion
    foot_L: np.ndarray         # (T, 3) foot point
    foot_R: np.ndarray
    yaw_L: np.ndarray
    yaw_R: np.ndarray
    pelvis_yaw: np.ndarray
    ground: np.ndarray         # (T,) height of the stance surface (for the ZMP)
    com_base: np.ndarray       # (T,) smoothed lower support height; CoM height = com_base + z_c
    support: np.ndarray        # 'D', 'L', 'R'
    clearance: np.ndarray      # (T,) smallest height of a swing-sole corner above the terrain (nan in stance)
    heel_off: np.ndarray = None  # (T, 2) the foot (L, R) is about to swing: its heel may lift (double support)
    steps: list = field(default_factory=list)


def _rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _sole_corners(p, th, sole, inset=0.003):
    """Sole corners, pulled 3 mm inwards so that a sole resting exactly on a shared stone edge
    is not counted as standing on the neighbouring, higher stone."""
    xb, xf, hw = sole
    xb, xf, hw = xb - inset, xf - inset, hw - inset
    c = np.array([[-xb, -hw], [-xb, hw], [xf, -hw], [xf, hw]])
    return p[:2] + c @ _rot(th).T


def _sole_centre(p, th, sole):
    xb, xf, _ = sole
    return p[:2] + _rot(th) @ np.array([(xf - xb) / 2, 0.0])


def _terrain_under(terrain, pts):
    hs = [terrain.height_at(q) for q in pts]
    return max([h for h in hs if h is not None], default=-np.inf)


def walking_motion_3d(plan, terrain, sole, gait=Gait(), foot_z=0.033, clearance=0.05, com_ref="min",
                      zmp_at="point"):
    L = plan.left.copy(); R = plan.right.copy()
    yL, yR = plan.yaw_left.copy(), plan.yaw_right.copy()
    ph = [("stand", gait.t_start, None, None)]
    for t in range(plan.n_steps):
        foot = plan.moving_foot(t)
        P, Y = (L, yL) if foot == "L" else (R, yR)
        if np.linalg.norm(P[t + 1] - P[t]) < gait.min_step and abs(Y[t + 1] - Y[t]) < 0.02:
            continue
        ph.append(("ds", gait.t_double, foot, t))
        ph.append(("swing", gait.t_single, foot, t))
    ph.append(("ds", gait.t_double, None, None))
    ph.append(("stand", gait.t_end, None, None))
    total = sum(p[1] for p in ph)
    tt = np.arange(0, total + 1e-9, gait.dt)
    n = len(tt)
    fl = np.zeros((n, 3)); fr = np.zeros((n, 3)); ylt = np.zeros(n); yrt = np.zeros(n)
    zmp_ref = np.zeros((n, 2)); ground = np.zeros(n); low = np.zeros(n); sup = np.full(n, "D", dtype="<U1")
    clear = np.full(n, np.nan)
    heel = np.zeros((n, 2), bool)
    cur = {"L": (L[0].copy(), yL[0]), "R": (R[0].copy(), yR[0])}

    def centre(ft):
        p, th = cur[ft]
        return _sole_centre(p, th, sole) if zmp_at == "centre" else p[:2].copy()

    def mid():
        return (centre("L") + centre("R")) / 2, (cur["L"][0][2] + cur["R"][0][2]) / 2

    t0 = 0.0
    steps = []
    for kind, dur, foot, ti in ph:
        idx = np.flatnonzero((tt >= t0 - 1e-9) & (tt < t0 + dur - 1e-9))
        if len(idx) == 0:
            t0 += dur
            continue
        s = (tt[idx] - t0) / dur
        if kind == "ds" and foot is not None:
            heel[idx, 0 if foot == "L" else 1] = True
        if kind == "stand":
            m_xy, m_z = mid()
            zmp_ref[idx] = m_xy; ground[idx] = m_z
        elif kind == "ds":
            if foot is None:
                tgt_xy, tgt_z = mid()
            else:
                other = "R" if foot == "L" else "L"
                tgt_xy, tgt_z = centre(other), cur[other][0][2]
            k0 = idx[0]
            prev_xy = zmp_ref[k0 - 1] if k0 > 0 else mid()[0]
            prev_z = ground[k0 - 1] if k0 > 0 else mid()[1]
            w = _smooth(s)
            zmp_ref[idx] = prev_xy + w[:, None] * (tgt_xy - prev_xy)
            ground[idx] = prev_z + w * (tgt_z - prev_z)
        else:
            other = "R" if foot == "L" else "L"
            zmp_ref[idx] = centre(other); ground[idx] = cur[other][0][2]
            sup[idx] = other
        # lower of the two supports (a swinging foot counts with the lower of its two stones):
        # the CoM height is referred to it, so the legs stay bent when one foot is still low
        zl, zr = cur["L"][0][2], cur["R"][0][2]
        if kind == "swing":
            P_ = L if foot == "L" else R
            zsw = min(P_[ti][2], P_[ti + 1][2])
            if foot == "L":
                zl = zsw
            else:
                zr = zsw
        low[idx] = min(zl, zr) if com_ref == "min" else 0.5 * (zl + zr)
        for ft, arr, yarr in (("L", fl, ylt), ("R", fr, yrt)):
            p, th = cur[ft]
            if kind == "swing" and ft == foot:
                P, Y = (L, yL) if ft == "L" else (R, yR)
                a, b = P[ti], P[ti + 1]
                ya, yb = Y[ti], Y[ti + 1]
                # the foot first lifts, then moves, then sets down: the horizontal motion and the
                # turn happen between s = 0.15 and 0.85, so the toe does not catch the riser of a
                # higher stone in front of it
                w = _smooth((s - 0.15) / 0.7)
                xy = a[:2] + w[:, None] * (b[:2] - a[:2])
                th_s = ya + w * (yb - ya)
                base = a[2] + (b[2] - a[2]) * w
                bump = np.sin(np.pi * s)
                # lift so that every sole corner clears the terrain under it by `clearance`
                # required clearance grows from 0 at lift-off to `clearance` at s = 0.2 and falls
                # back to 0 at touch-down, so the foot can leave and reach its own stone
                ramp = np.minimum(1.0, bump / np.sin(0.2 * np.pi))
                hs = np.array([_terrain_under(terrain, _sole_corners(np.r_[xy[k], 0], th_s[k], sole))
                               for k in range(len(s))])
                need = 0.0
                for k in range(len(s)):
                    if 0.03 < s[k] < 0.97 and np.isfinite(hs[k]):
                        need = max(need, (hs[k] + clearance * ramp[k] - base[k]) / bump[k])
                lift = max(gait.swing_height, need)
                z = base + lift * bump
                arr[idx, :2] = xy; arr[idx, 2] = z + foot_z; yarr[idx] = th_s
                for k, kk in enumerate(idx):
                    if 0.2 <= s[k] <= 0.8:
                        clear[kk] = z[k] - hs[k] if np.isfinite(hs[k]) else np.inf
                steps.append((t0, t0 + dur, foot, a.copy(), b.copy(), float(lift)))
            else:
                arr[idx, :2] = p[:2]; arr[idx, 2] = p[2] + foot_z; yarr[idx] = th
        if kind == "swing":
            P, Y = (L, yL) if foot == "L" else (R, yR)
            cur[foot] = (P[ti + 1].copy(), Y[ti + 1])
        t0 += dur
    for ft, arr, yarr in (("L", fl, ylt), ("R", fr, yrt)):
        p, th = cur[ft]
        arr[-1, :2] = p[:2]; arr[-1, 2] = p[2] + foot_z; yarr[-1] = th
    zmp_ref[-1], ground[-1] = mid()
    low[-1] = min(cur["L"][0][2], cur["R"][0][2]) if com_ref == "min" else 0.5 * (cur["L"][0][2] + cur["R"][0][2])

    com = np.zeros((n, 3)); zmp = np.zeros((n, 2))
    for k in range(2):
        com[:, k], zmp[:, k] = zmp_tracking(zmp_ref[:, k], gait.z_com, gait.dt)
    # the CoM height follows the stance surface, low-pass filtered (Gaussian, 0.3 s) so that its
    # vertical acceleration, which the constant-height model neglects, stays small
    sig = 0.3 / gait.dt
    kk = np.arange(-int(4 * sig), int(4 * sig) + 1)
    g = np.exp(-0.5 * (kk / sig) ** 2); g /= g.sum()
    # a swing that starts a step down lowers the profile in advance: use the running minimum
    # of `low` over the next 0.4 s before smoothing
    ahead = int(0.4 / gait.dt)
    low_a = np.array([low[k:k + ahead + 1].min() for k in range(n)]) if com_ref == "min" else low
    ground_s = np.convolve(np.pad(low_a, len(kk) // 2, mode="edge"), g, mode="valid")
    com[:, 2] = ground_s + gait.z_com
    # ZMP with the vertical motion of the CoM, on the stance surface
    acc = np.gradient(np.gradient(com, gait.dt, axis=0), gait.dt, axis=0)
    zmp3 = com[:, :2] - ((com[:, 2] - ground) / (acc[:, 2] + G))[:, None] * acc[:, :2]
    pel = 0.5 * (ylt + yrt)
    return WalkingMotion3D(tt, com, zmp_ref, zmp, zmp3, fl, fr, ylt, yrt, pel, ground, ground_s, sup, clear,
                           heel_off=heel, steps=steps)
