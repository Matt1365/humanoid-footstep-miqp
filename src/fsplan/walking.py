"""From a footstep plan to a walking motion: timing, ZMP reference, centre-of-mass
trajectory by preview control of the linear inverted pendulum, and swing-foot paths.

Linear inverted pendulum (cart-table form, Kajita et al. 2003), per horizontal axis:
    x_ddot = (g / z_c) (x - p)        p: zero-moment point (ZMP)
Discrete state X = [x, x_dot, x_ddot], input u = jerk, output p = x - (z_c/g) x_ddot.
The centre-of-mass path minimises sum (p - p_ref)^2 + r u^2 over the whole walk,
the full-horizon limit of ZMP preview control.
"""
from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass
class Gait:
    t_single: float = 0.7      # single support (swing) time per step [s]
    t_double: float = 0.25     # double support time between steps [s]
    t_start: float = 1.0       # standing still before the first step [s]
    t_end: float = 1.5         # standing still after the last step [s]
    swing_height: float = 0.07  # foot clearance at mid-swing [m]
    z_com: float = 0.66        # constant centre-of-mass height [m]
    dt: float = 0.01           # control and animation sample time [s]
    min_step: float = 0.01     # shorter moves are treated as a weight shift only


@dataclass
class WalkingMotion:
    t: np.ndarray
    com: np.ndarray            # (T, 2)
    zmp_ref: np.ndarray        # (T, 2)
    zmp: np.ndarray            # (T, 2) ZMP of the planned centre-of-mass motion
    foot_L: np.ndarray         # (T, 3)
    foot_R: np.ndarray         # (T, 3)
    support: np.ndarray        # (T,) 'D', 'L' or 'R' (stance foot during single support)
    steps: list                # list of (t0, t1, foot, from, to)
    gait: Gait


def _phases(plan, gait):
    """Sequence of (kind, duration, foot, start, end) with kind in {'stand', 'ds', 'swing'}."""
    L, R = plan.left.copy(), plan.right.copy()
    ph = [("stand", gait.t_start, None, None, None)]
    for t in range(plan.n_steps):
        foot = plan.moving_foot(t)
        a, b = (L[t], L[t + 1]) if foot == "L" else (R[t], R[t + 1])
        if np.linalg.norm(b - a) < gait.min_step:
            continue
        ph.append(("ds", gait.t_double, foot, a, b))
        ph.append(("swing", gait.t_single, foot, a, b))
    ph.append(("ds", gait.t_double, None, None, None))
    ph.append(("stand", gait.t_end, None, None, None))
    return ph


def _smooth(s):
    """Quintic blend 0 -> 1 with zero velocity and acceleration at both ends."""
    s = np.clip(s, 0, 1)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def lipm_matrices(z_c, dt):
    A = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt], [0, 0, 1]])
    B = np.array([dt ** 3 / 6, dt ** 2 / 2, dt])
    C = np.array([1.0, 0.0, -z_c / G])
    return A, B, C


def zmp_tracking(p_ref, z_c, dt, r=1e-6, w_end=1e3):
    """Centre-of-mass path (one axis) whose ZMP follows p_ref.

    Solved over the whole horizon at once (the full-preview limit of preview
    control): minimise sum (p_k - p_ref_k)^2 + r u_k^2 + w_end |x_T - [p_end, 0, 0]|^2,
    with the cart-table model x_{k+1} = A x_k + B u_k, p_k = C x_k and u = jerk.
    The start is at rest above p_ref[0].
    """
    A, B, C = lipm_matrices(z_c, dt)
    T = len(p_ref)
    x0 = np.array([p_ref[0], 0.0, 0.0])
    # x_k = A^k x0 + sum_{j<k} A^(k-1-j) B u_j
    Ak = [np.eye(3)]
    for _ in range(T):
        Ak.append(A @ Ak[-1])
    AkB = np.array([a @ B for a in Ak])                      # (T+1, 3)
    Pu = np.zeros((T, T)); Px = np.zeros(T)
    for k in range(T):
        Px[k] = C @ Ak[k] @ x0
        Pu[k, :k] = (AkB[k - 1::-1][:k] @ C) if k else 0.0
    XuT = np.array([AkB[T - 1 - j] for j in range(T)]).T      # (3, T): x_T from u
    xT0 = Ak[T] @ x0
    target = np.array([p_ref[-1], 0.0, 0.0])
    H = Pu.T @ Pu + r * np.eye(T) + w_end * XuT.T @ XuT
    g = Pu.T @ (p_ref - Px) + w_end * XuT.T @ (target - xT0)
    u = np.linalg.solve(H, g)
    xs = np.zeros(T); ps = np.zeros(T); x = x0.copy()
    for k in range(T):
        xs[k], ps[k] = x[0], C @ x
        x = A @ x + B * u[k]
    return xs, ps


def walking_motion(plan, gait=Gait(), foot_z=0.0, stone_z=None):
    """Build the full walking motion of a footstep plan.

    foot_z: height of the foot reference point above the stone surface.
    stone_z: optional function (x, y) -> surface height (3D terrains).
    """
    hz = (lambda p: 0.0) if stone_z is None else stone_z
    ph = _phases(plan, gait)
    total = sum(p[1] for p in ph)
    t = np.arange(0, total + 1e-9, gait.dt)
    n = len(t)
    zmp_ref = np.zeros((n, 2)); fl = np.zeros((n, 3)); fr = np.zeros((n, 3))
    sup = np.full(n, "D", dtype="<U1")
    curL, curR = plan.left[0].copy(), plan.right[0].copy()
    steps = []
    t0 = 0.0
    for kind, dur, foot, a, b in ph:
        idx = (t >= t0 - 1e-9) & (t < t0 + dur - 1e-9)
        s = (t[idx] - t0) / dur
        mid = (curL + curR) / 2
        if kind == "stand":
            zmp_ref[idx] = mid
        elif kind == "ds":
            # shift the ZMP from the feet midpoint (or previous stance) to the next stance foot
            if foot is None:
                tgt = mid
            else:
                tgt = curR if foot == "L" else curL
            prev = zmp_ref[np.flatnonzero(idx)[0] - 1] if np.flatnonzero(idx)[0] > 0 else mid
            zmp_ref[idx] = prev + _smooth(s)[:, None] * (tgt - prev)
        else:   # swing
            stance = curR if foot == "L" else curL
            zmp_ref[idx] = stance
            sup[idx] = "R" if foot == "L" else "L"
            steps.append((t0, t0 + dur, foot, a.copy(), b.copy()))
        # feet
        for arr, cur, which in ((fl, curL, "L"), (fr, curR, "R")):
            if kind == "swing" and foot == which:
                w = _smooth(s)[:, None]
                xy = a + w * (b - a)
                z0, z1 = hz(a), hz(b)
                lift = gait.swing_height * np.sin(np.pi * np.clip(s, 0, 1))
                arr[idx, :2] = xy
                arr[idx, 2] = z0 + (z1 - z0) * _smooth(s) + lift + foot_z
            else:
                arr[idx, :2] = cur
                arr[idx, 2] = hz(cur) + foot_z
        if kind == "swing":
            if foot == "L":
                curL = b.copy()
            else:
                curR = b.copy()
        t0 += dur
    # fill a possible last sample
    for arr, cur in ((fl, curL), (fr, curR)):
        arr[-1, :2] = cur; arr[-1, 2] = hz(cur) + foot_z
    zmp_ref[-1] = (curL + curR) / 2
    com = np.zeros((n, 2)); zmp = np.zeros((n, 2))
    for k in range(2):
        com[:, k], zmp[:, k] = zmp_tracking(zmp_ref[:, k], gait.z_com, gait.dt)
    return WalkingMotion(t, com, zmp_ref, zmp, fl, fr, sup, steps, gait)
