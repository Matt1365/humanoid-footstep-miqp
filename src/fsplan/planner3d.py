"""Stage 3: footstep MIQP on stones at different heights, with foot yaw.

Extends the stage 2 formulation (whole sole on the stone) by
  - stone heights: the height of a foothold is z[t] = sum_i d[t, i] z_i, linear in the
    stone binaries, and the height difference between the feet is limited,
  - foot yaw theta with cos and sin approximated piecewise linearly on K segments
    (one binary per segment, as in Deits and Tedrake 2014); the sole corners
    p + R(theta) c_k are then linear in (p, cos, sin), so the sole constraint stays linear,
  - a reach region written in the frame of the left foot: the right foot lies in the
    intersection of two discs centred at p_L + R(theta_L) d_j, each disc replaced by an
    inscribed regular polygon. A rotated box would need R(theta)^T (p_R - p_L), which is
    bilinear; a disc is invariant to rotation, so only R(theta_L) d_j appears, and that is
    linear in (cos, sin).

Decision variables for t = 0..N: p_L, p_R (x, y), theta_L, theta_R, cos and sin of both,
stone binaries d_L, d_R, yaw-segment binaries, and the binary f (left foot first).
"""
from dataclasses import dataclass
import time

import numpy as np
from pydrake.solvers import ClarabelSolver, MathematicalProgram, MixedIntegerBranchAndBound


@dataclass
class FootstepPlan3D:
    left: np.ndarray        # (N+1, 3) x, y, z of the left foot point (z = stone surface)
    right: np.ndarray
    yaw_left: np.ndarray    # (N+1,)
    yaw_right: np.ndarray
    stone_left: np.ndarray
    stone_right: np.ndarray
    first_left: bool
    cost: float
    solve_time: float
    n_binaries: int
    n_steps: int

    def moving_foot(self, t):
        even = t % 2 == 0
        return "L" if (even == self.first_left) else "R"

    def route(self, terrain):
        names = []
        for t in range(self.n_steps + 1):
            for k in (self.stone_left[t], self.stone_right[t]):
                n = terrain[k].name
                if n not in names:
                    names.append(n)
        return names


def _rot(c, s, v):
    """R(theta) v for a constant 2-vector v, linear in the expressions c, s."""
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def plan_footsteps_3d(terrain, n_steps, sole, backend="scip", **kw):
    """Stage 3 MIQP. backend "scip" (default) or "drake" (Drake's own branch and bound)."""
    if backend == "scip":
        return _plan_scip(terrain, n_steps, sole, **kw)
    return _plan_drake(terrain, n_steps, sole, **kw)


def _plan_drake(terrain, n_steps, sole, step_max=0.64, foot_offset=0.2,
                      start_yaw=0.0, goal_yaw=0.0, yaw_range=None, n_yaw=6, yaw_step=0.45,
                      yaw_between_feet=0.35, dz_max=0.12, width=(0.12, 0.36), disc_r=0.6,
                      n_poly=16, w_yaw=0.2, w_z=1.0, time_limit=None, max_nodes=None, reach_shrink=0.3):
    """Drake branch and bound. yaw_range = (lo, hi) enables foot yaw; None keeps yaw = start_yaw."""
    prog = MathematicalProgram()
    n_st = len(terrain)
    T = n_steps + 1
    pL = prog.NewContinuousVariables(T, 2, "pL")
    pR = prog.NewContinuousVariables(T, 2, "pR")
    dL = prog.NewBinaryVariables(T, n_st, "dL")
    dR = prog.NewBinaryVariables(T, n_st, "dR")
    f = prog.NewBinaryVariables(1, "first_left")[0]
    zs = np.array([s.z for s in terrain.stones])
    n_bin = 2 * T * n_st + 1

    # --- yaw: theta, cos, sin per foot and step
    if yaw_range is None:
        cL = np.full(T, np.cos(start_yaw)); sL = np.full(T, np.sin(start_yaw))
        cR, sR = cL.copy(), sL.copy()
        thL = thR = None
    else:
        lo_y, hi_y = yaw_range
        thL = prog.NewContinuousVariables(T, "thL"); thR = prog.NewContinuousVariables(T, "thR")
        cL = prog.NewContinuousVariables(T, "cL"); sL = prog.NewContinuousVariables(T, "sL")
        cR = prog.NewContinuousVariables(T, "cR"); sR = prog.NewContinuousVariables(T, "sR")
        phi = np.linspace(lo_y, hi_y, n_yaw + 1)
        Mth = hi_y - lo_y
        for th, c, s, name in ((thL, cL, sL, "yL"), (thR, cR, sR, "yR")):
            y = prog.NewBinaryVariables(T, n_yaw, name)
            n_bin += T * n_yaw
            for t in range(T):
                prog.AddLinearConstraint(th[t] >= lo_y)
                prog.AddLinearConstraint(th[t] <= hi_y)
                prog.AddLinearEqualityConstraint(np.ones((1, n_yaw)), [1.0], y[t])
                for k in range(n_yaw):
                    a, b = phi[k], phi[k + 1]
                    prog.AddLinearConstraint(th[t] >= a - Mth * (1 - y[t, k]))
                    prog.AddLinearConstraint(th[t] <= b + Mth * (1 - y[t, k]))
                    for fun, var in ((np.cos, c), (np.sin, s)):
                        slope = (fun(b) - fun(a)) / (b - a)
                        line = fun(a) + slope * (th[t] - a)
                        Mc = 2.0 + abs(slope) * Mth
                        prog.AddLinearConstraint(var[t] - line <= Mc * (1 - y[t, k]))
                        prog.AddLinearConstraint(line - var[t] <= Mc * (1 - y[t, k]))
        for th, val in ((thL[0], start_yaw), (thR[0], start_yaw), (thL[-1], goal_yaw), (thR[-1], goal_yaw)):
            prog.AddLinearEqualityConstraint(th == val)
        for t in range(T):
            prog.AddLinearConstraint(thL[t] - thR[t] <= yaw_between_feet)
            prog.AddLinearConstraint(thR[t] - thL[t] <= yaw_between_feet)

    # --- start and goal: feet symmetric about the stone centre, across the walking direction
    def stance(stone, yaw):
        n = np.array([-np.sin(yaw), np.cos(yaw)]) * foot_offset / 2
        return stone.center + n, stone.center - n
    for (p, q), (stone, yaw) in (((pL[0], pR[0]), (terrain.start, start_yaw)),
                                 ((pL[-1], pR[-1]), (terrain.goal, goal_yaw))):
        a, b = stance(stone, yaw)
        prog.AddLinearEqualityConstraint(np.eye(2), a, p)
        prog.AddLinearEqualityConstraint(np.eye(2), b, q)

    # --- one stone per foot, whole sole on the stone (corners linear in p, cos, sin)
    xb, xf, hw = sole
    corners = np.array([[-xb, -hw], [-xb, hw], [xf, -hw], [xf, hw]])
    if yaw_range is not None:
        # the chords of the piecewise-linear cos/sin lie inside the unit circle, so the modelled
        # rotation shrinks the sole by up to cos(half segment); enlarging the corners by the
        # inverse keeps the true, turned sole inside the stone
        corners = corners / np.cos((yaw_range[1] - yaw_range[0]) / n_yaw / 2)
    M = terrain.big_m() + np.max(np.linalg.norm(corners, axis=1))
    for t in range(T):
        prog.AddLinearEqualityConstraint(np.ones((1, n_st)), [1.0], dL[t])
        prog.AddLinearEqualityConstraint(np.ones((1, n_st)), [1.0], dR[t])
        for p, d, c, s in ((pL[t], dL[t], cL[t], sL[t]), (pR[t], dR[t], cR[t], sR[t])):
            pts = [p + _rot(c, s, ck) for ck in corners]
            for i, st in enumerate(terrain.stones):
                for q in pts:
                    for r in range(4):
                        prog.AddLinearConstraint(st.A[r] @ q + M[r] * d[i] <= st.b[r] + M[r])

    # --- heights: step-height limit between the feet
    zL = [dL[t] @ zs for t in range(T)]
    zR = [dR[t] @ zs for t in range(T)]
    for t in range(T):
        prog.AddLinearConstraint(zL[t] - zR[t] <= dz_max)
        prog.AddLinearConstraint(zR[t] - zL[t] <= dz_max)

    # --- reach: right foot in two discs fixed to the left foot frame (lens)
    w_min, w_max = width
    discs = [np.array([0.0, -w_min - disc_r]), np.array([0.0, -w_max + disc_r])]
    u = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, n_poly, endpoint=False)])
    rin = disc_r * np.cos(np.pi / n_poly)
    vz = prog.NewContinuousVariables(T, "vz")
    for t in range(T):
        prog.AddLinearConstraint(vz[t] >= zL[t] - zR[t])
        prog.AddLinearConstraint(vz[t] >= zR[t] - zL[t])
        for dj in discs:
            e = pR[t] - pL[t] - _rot(cL[t], sL[t], dj)
            for uj in u:
                prog.AddLinearConstraint(uj @ e + reach_shrink * vz[t] <= rin)

    # --- alternation: one foot moves per step, the other stays (position and yaw)
    for t in range(n_steps):
        left_moves = f if t % 2 == 0 else 1 - f
        right_moves = 1 - left_moves
        for p, mv in ((pL, left_moves), (pR, right_moves)):
            for k in range(2):
                dp = p[t + 1, k] - p[t, k]
                prog.AddLinearConstraint(dp <= step_max * mv)
                prog.AddLinearConstraint(-dp <= step_max * mv)
        if thL is not None:
            for th, mv in ((thL, left_moves), (thR, right_moves)):
                prog.AddLinearConstraint(th[t + 1] - th[t] <= yaw_step * mv)
                prog.AddLinearConstraint(th[t] - th[t + 1] <= yaw_step * mv)

    # --- cost: squared steps, yaw changes, height changes
    for t in range(n_steps):
        for p in (pL, pR):
            st = p[t + 1] - p[t]
            prog.AddQuadraticCost(st @ st)
        if thL is not None:
            for th in (thL, thR):
                prog.AddQuadraticCost(w_yaw * (th[t + 1] - th[t]) ** 2)
        for z in (zL, zR):
            dz = z[t + 1] - z[t]
            prog.AddQuadraticCost(w_z * dz * dz)

    t0 = time.perf_counter()
    opts = MixedIntegerBranchAndBound.Options()
    if max_nodes is not None:
        opts.max_explored_nodes = int(max_nodes)
    bnb = MixedIntegerBranchAndBound(prog, ClarabelSolver().solver_id(), opts)
    status = bnb.Solve()
    dt = time.perf_counter() - t0
    if status != status.kSolutionFound:
        raise ValueError(f"no footstep plan exists ({status})")
    sol = lambda v: np.asarray(bnb.GetSolution(v))
    sl, sr = np.argmax(sol(dL), axis=1), np.argmax(sol(dR), axis=1)
    if thL is None:
        yl = yr = np.full(T, start_yaw)
    else:
        yl, yr = sol(thL), sol(thR)
    left = np.column_stack([sol(pL), zs[sl]])
    right = np.column_stack([sol(pR), zs[sr]])
    return FootstepPlan3D(left, right, yl, yr, sl, sr, bool(round(float(sol(f)))),
                          float(bnb.GetOptimalCost()), dt, n_bin, n_steps)


def _plan_scip(terrain, n_steps, sole, step_max=0.64, foot_offset=0.2,
               start_yaw=0.0, goal_yaw=0.0, yaw_range=None, n_yaw=6, yaw_step=0.45,
               yaw_between_feet=0.35, dz_max=0.12, width=(0.12, 0.36), disc_r=0.6,
               n_poly=16, w_yaw=0.2, w_z=1.0, time_limit=600, gap=1e-4, threads=1, verbose=False,
               reach_shrink=0.3):
    """The same MIQP as _plan_drake, solved with SCIP (branch and cut)."""
    from pyscipopt import Model, quicksum
    m = Model("footsteps3d")
    if not verbose:
        m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", gap)
    n_st = len(terrain)
    T = n_steps + 1
    BIG = 1e3
    P = {}
    for ft in "LR":
        P[ft] = [[m.addVar(lb=-BIG, ub=BIG, name=f"p{ft}{t}{k}") for k in range(2)] for t in range(T)]
    D = {ft: [[m.addVar(vtype="B", name=f"d{ft}{t}_{i}") for i in range(n_st)] for t in range(T)] for ft in "LR"}
    f = m.addVar(vtype="B", name="f")
    zs = np.array([s.z for s in terrain.stones])
    n_bin = 2 * T * n_st + 1

    if yaw_range is None:
        C = {ft: [np.cos(start_yaw)] * T for ft in "LR"}
        S = {ft: [np.sin(start_yaw)] * T for ft in "LR"}
        TH = None
    else:
        lo_y, hi_y = yaw_range
        phi = np.linspace(lo_y, hi_y, n_yaw + 1)
        Mth = hi_y - lo_y
        TH, C, S = {}, {}, {}
        for ft in "LR":
            TH[ft] = [m.addVar(lb=lo_y, ub=hi_y, name=f"th{ft}{t}") for t in range(T)]
            C[ft] = [m.addVar(lb=-1, ub=1, name=f"c{ft}{t}") for t in range(T)]
            S[ft] = [m.addVar(lb=-1, ub=1, name=f"s{ft}{t}") for t in range(T)]
            for t in range(T):
                y = [m.addVar(vtype="B", name=f"y{ft}{t}_{k}") for k in range(n_yaw)]
                n_bin += n_yaw
                m.addCons(quicksum(y) == 1)
                for k in range(n_yaw):
                    a, b = phi[k], phi[k + 1]
                    m.addCons(TH[ft][t] >= a - Mth * (1 - y[k]))
                    m.addCons(TH[ft][t] <= b + Mth * (1 - y[k]))
                    for fun, var in ((np.cos, C[ft][t]), (np.sin, S[ft][t])):
                        slope = (fun(b) - fun(a)) / (b - a)
                        line = fun(a) + slope * (TH[ft][t] - a)
                        Mc = 2.0 + abs(slope) * Mth
                        m.addCons(var - line <= Mc * (1 - y[k]))
                        m.addCons(line - var <= Mc * (1 - y[k]))
        for ft in "LR":
            m.addCons(TH[ft][0] == start_yaw)
            m.addCons(TH[ft][-1] == goal_yaw)
        for t in range(T):
            m.addCons(TH["L"][t] - TH["R"][t] <= yaw_between_feet)
            m.addCons(TH["R"][t] - TH["L"][t] <= yaw_between_feet)

    def stance(stone, yaw):
        n = np.array([-np.sin(yaw), np.cos(yaw)]) * foot_offset / 2
        return stone.center + n, stone.center - n
    for t, (stone, yaw) in ((0, (terrain.start, start_yaw)), (T - 1, (terrain.goal, goal_yaw))):
        a, b = stance(stone, yaw)
        for k in range(2):
            m.addCons(P["L"][t][k] == float(a[k]))
            m.addCons(P["R"][t][k] == float(b[k]))

    xb, xf, hw = sole
    corners = np.array([[-xb, -hw], [-xb, hw], [xf, -hw], [xf, hw]])
    if yaw_range is not None:
        # the chords of the piecewise-linear cos/sin lie inside the unit circle, so the modelled
        # rotation shrinks the sole by up to cos(half segment); enlarging the corners by the
        # inverse keeps the true, turned sole inside the stone
        corners = corners / np.cos((yaw_range[1] - yaw_range[0]) / n_yaw / 2)
    M = terrain.big_m() + np.max(np.linalg.norm(corners, axis=1))
    for t in range(T):
        for ft in "LR":
            m.addCons(quicksum(D[ft][t]) == 1)
            p, c, s = P[ft][t], C[ft][t], S[ft][t]
            pts = [(p[0] + c * ck[0] - s * ck[1], p[1] + s * ck[0] + c * ck[1]) for ck in corners]
            for i, st in enumerate(terrain.stones):
                for q in pts:
                    for r in range(4):
                        m.addCons(float(st.A[r, 0]) * q[0] + float(st.A[r, 1]) * q[1] + float(M[r]) * D[ft][t][i]
                                  <= float(st.b[r] + M[r]))
    Z = {ft: [quicksum(float(zs[i]) * D[ft][t][i] for i in range(n_st)) for t in range(T)] for ft in "LR"}
    for t in range(T):
        m.addCons(Z["L"][t] - Z["R"][t] <= dz_max)
        m.addCons(Z["R"][t] - Z["L"][t] <= dz_max)

    w_min, w_max = width
    discs = [np.array([0.0, -w_min - disc_r]), np.array([0.0, -w_max + disc_r])]
    U = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, n_poly, endpoint=False)]
    rin = disc_r * np.cos(np.pi / n_poly)
    for t in range(T):
        c, s = C["L"][t], S["L"][t]
        # the lens shrinks with the height difference of the feet: a foot on a higher or lower
        # stone cannot be as far ahead or behind (v >= |z_L - z_R|)
        v = m.addVar(lb=0, ub=1, name=f"v{t}")
        m.addCons(v >= Z["L"][t] - Z["R"][t])
        m.addCons(v >= Z["R"][t] - Z["L"][t])
        for dj in discs:
            ex = P["R"][t][0] - P["L"][t][0] - (c * dj[0] - s * dj[1])
            ey = P["R"][t][1] - P["L"][t][1] - (s * dj[0] + c * dj[1])
            for u in U:
                m.addCons(float(u[0]) * ex + float(u[1]) * ey + reach_shrink * v <= rin)

    for t in range(n_steps):
        lm = f if t % 2 == 0 else 1 - f
        for ft, mv in (("L", lm), ("R", 1 - lm)):
            for k in range(2):
                dp = P[ft][t + 1][k] - P[ft][t][k]
                m.addCons(dp <= step_max * mv)
                m.addCons(-dp <= step_max * mv)
            if TH is not None:
                m.addCons(TH[ft][t + 1] - TH[ft][t] <= yaw_step * mv)
                m.addCons(TH[ft][t] - TH[ft][t + 1] <= yaw_step * mv)

    terms = []
    for t in range(n_steps):
        for ft in "LR":
            dx = P[ft][t + 1][0] - P[ft][t][0]
            dy = P[ft][t + 1][1] - P[ft][t][1]
            terms += [dx * dx, dy * dy]
            dz = Z[ft][t + 1] - Z[ft][t]
            terms.append(w_z * dz * dz)
            if TH is not None:
                dth = TH[ft][t + 1] - TH[ft][t]
                terms.append(w_yaw * dth * dth)
    obj = m.addVar(lb=0, ub=None, name="obj")
    m.addCons(obj >= quicksum(terms))
    m.setObjective(obj, "minimize")

    m.setParam("parallel/maxnthreads", threads)
    t0 = time.perf_counter()
    m.optimize()
    dt = time.perf_counter() - t0
    if m.getNSols() == 0:
        raise ValueError(f"no footstep plan exists ({m.getStatus()})")
    val = m.getVal
    pl = np.array([[val(P["L"][t][k]) for k in range(2)] for t in range(T)])
    pr = np.array([[val(P["R"][t][k]) for k in range(2)] for t in range(T)])
    sl = np.array([int(np.argmax([val(v) for v in D["L"][t]])) for t in range(T)])
    sr = np.array([int(np.argmax([val(v) for v in D["R"][t]])) for t in range(T)])
    if TH is None:
        yl = yr = np.full(T, start_yaw)
    else:
        yl = np.array([val(v) for v in TH["L"]]); yr = np.array([val(v) for v in TH["R"]])
    plan = FootstepPlan3D(np.column_stack([pl, zs[sl]]), np.column_stack([pr, zs[sr]]), yl, yr, sl, sr,
                          bool(round(val(f))), float(m.getObjVal()), dt, n_bin, n_steps)
    plan.status = m.getStatus()
    plan.gap = m.getGap()
    return plan
