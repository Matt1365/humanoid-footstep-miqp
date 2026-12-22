"""Mixed-integer quadratic program for footstep planning (Deits and Tedrake, 2014).

Decision variables, for steps t = 0..N:
    p_L[t], p_R[t] in R^2      positions of the left and right foot
    d_L[t, i], d_R[t, i]       binaries: foot on stone i at step t
    f                          binary: 1 if the left foot moves first

Constraints:
    p[0] and p[N] fixed at the start and goal stones,
    |p_L[t] - p_R[t]|_inf <= s/2                    (kinematic reach between the feet)
    w_min <= p_L,y[t] - p_R,y[t] <= w_max           (optional, robot model: the left foot
                                                     stays left of the right foot, and
                                                     the stance width has its own limit)
    |p_L[t+1] - p_L[t]| <= s * (f or 1-f)           (only one foot moves per step,
    |p_R[t+1] - p_R[t]| <= s * (1-f or f)            the feet alternate)
    sum_i d[t, i] = 1                               (each foot on exactly one stone)
    A_i p[t] <= b_i + (1 - d[t, i]) M               (big-M disjunction)
Objective:
    sum_t |p_L[t+1] - p_L[t]|^2 + |p_R[t+1] - p_R[t]|^2

The problem is solved to global optimality with branch and bound.
"""
from dataclasses import dataclass
import time

import numpy as np
from pydrake.solvers import MathematicalProgram, MixedIntegerBranchAndBound, OsqpSolver, ClarabelSolver


@dataclass
class FootstepPlan:
    left: np.ndarray            # (N+1, 2)
    right: np.ndarray           # (N+1, 2)
    stone_left: np.ndarray      # (N+1,) index of the stone under the left foot
    stone_right: np.ndarray
    first_left: bool
    cost: float
    solve_time: float
    n_binaries: int
    n_steps: int

    def moving_foot(self, t):
        """'L' or 'R': the foot that may move between step t and t+1."""
        even = t % 2 == 0
        return "L" if (even == self.first_left) else "R"

    def step_lengths(self):
        return (np.linalg.norm(np.diff(self.left, axis=0), axis=1),
                np.linalg.norm(np.diff(self.right, axis=0), axis=1))

    def route(self, terrain):
        """Names of the stones visited, in order, without repeats."""
        names = []
        for t in range(self.n_steps + 1):
            for k in (self.stone_left[t], self.stone_right[t]):
                n = terrain[k].name
                if n not in names:
                    names.append(n)
        return names


def plan_footsteps(terrain, n_steps, step_span, foot_offset=0.2, one_stone_per_foot=True,
                   big_m=None, min_width=None, max_width=None, sole=None, solver="osqp"):
    """Solve the footstep MIQP; raises ValueError when no plan exists.

    sole = (x_back, x_front, half_width) of the foot sole around the foot point. When
    given, the whole sole, not only the foot point, must lie on the selected stone:
    for every stone row a_r x <= b_r the support function of the sole,
    h_r = max over the sole corners c of a_r c, is added, a_r p + h_r <= b_r.
    For a convex sole and convex stones this is exact. With sole=None the foot is a
    point, as in the original formulation.
    """
    prog = MathematicalProgram()
    n_st = len(terrain)
    pL = prog.NewContinuousVariables(n_steps + 1, 2, "pL")
    pR = prog.NewContinuousVariables(n_steps + 1, 2, "pR")
    dL = prog.NewBinaryVariables(n_steps + 1, n_st, "dL")
    dR = prog.NewBinaryVariables(n_steps + 1, n_st, "dR")
    f = prog.NewBinaryVariables(1, "first_left")[0]

    # start and goal: left foot on the stone centre, right foot one foot-offset to the right
    off = np.array([0.0, foot_offset])
    for p, val in ((pL[0], terrain.start.center), (pR[0], terrain.start.center - off),
                   (pL[-1], terrain.goal.center), (pR[-1], terrain.goal.center - off)):
        prog.AddLinearEqualityConstraint(np.eye(2), val, p)

    half = step_span / 2
    for t in range(n_steps + 1):
        prog.AddLinearConstraint(pL[t, 0] - pR[t, 0] <= half)
        prog.AddLinearConstraint(pR[t, 0] - pL[t, 0] <= half)
        if min_width is None:          # symmetric square of the course model
            prog.AddLinearConstraint(pL[t, 1] - pR[t, 1] <= half)
            prog.AddLinearConstraint(pR[t, 1] - pL[t, 1] <= half)
        else:                          # stance-width band of a real biped
            prog.AddLinearConstraint(pL[t, 1] - pR[t, 1] >= min_width)
            prog.AddLinearConstraint(pL[t, 1] - pR[t, 1] <= (half if max_width is None else max_width))

    for t in range(n_steps):
        left_moves = f if t % 2 == 0 else 1 - f
        right_moves = 1 - left_moves
        for k in range(2):
            dl = pL[t + 1, k] - pL[t, k]
            dr = pR[t + 1, k] - pR[t, k]
            prog.AddLinearConstraint(dl <= step_span * left_moves)
            prog.AddLinearConstraint(-dl <= step_span * left_moves)
            prog.AddLinearConstraint(dr <= step_span * right_moves)
            prog.AddLinearConstraint(-dr <= step_span * right_moves)

    if one_stone_per_foot:
        for t in range(n_steps + 1):
            prog.AddLinearEqualityConstraint(np.ones((1, n_st)), [1.0], dL[t])
            prog.AddLinearEqualityConstraint(np.ones((1, n_st)), [1.0], dR[t])

    if sole is None:
        corners = np.zeros((1, 2))
    else:
        xb, xf, hw = sole
        corners = np.array([[-xb, -hw], [-xb, hw], [xf, -hw], [xf, hw]])
    # smallest valid M: the sole offset h_r adds to the largest violation over the box
    h_max = np.max([np.max(corners @ s.A.T, axis=0) for s in terrain.stones], axis=0)
    M = terrain.big_m() + h_max if big_m is None else np.broadcast_to(big_m, (4,))
    for t in range(n_steps + 1):
        for i, s in enumerate(terrain.stones):
            h = np.max(corners @ s.A.T, axis=0)
            for p, d in ((pL[t], dL[t, i]), (pR[t], dR[t, i])):
                for r in range(4):
                    prog.AddLinearConstraint(s.A[r] @ p + M[r] * d <= s.b[r] - h[r] + M[r])

    for t in range(n_steps):
        for p in (pL, pR):
            step = p[t + 1] - p[t]
            prog.AddQuadraticCost(step @ step)

    t0 = time.perf_counter()
    sid = OsqpSolver().solver_id() if solver == "osqp" else ClarabelSolver().solver_id()
    bnb = MixedIntegerBranchAndBound(prog, sid)
    status = bnb.Solve()
    dt = time.perf_counter() - t0
    if status != status.kSolutionFound:
        raise ValueError(f"no footstep plan exists ({status})")

    sol = lambda v: np.asarray(bnb.GetSolution(v))
    return FootstepPlan(
        left=sol(pL), right=sol(pR),
        stone_left=np.argmax(sol(dL), axis=1), stone_right=np.argmax(sol(dR), axis=1),
        first_left=bool(round(float(sol(f)))), cost=float(bnb.GetOptimalCost()),
        solve_time=dt, n_binaries=2 * (n_steps + 1) * n_st + 1, n_steps=n_steps)
