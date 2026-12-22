"""Stage 3: stones at different heights, stairs, a bar to step over, a turn and a slalom.

Plans every stage 3 terrain with the MIQP of planner3d (SCIP) and compares the solvers.
Writes results/phase3.json.
    python scripts/run_phase3.py
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fsplan import Terrain, plan_footsteps, plan_footsteps_3d  # noqa: E402
from fsplan.humanoid import G1_SOLE  # noqa: E402

RES = os.path.join(ROOT, "results")
YAW90 = dict(yaw_range=(-0.2, np.pi / 2 + 0.2), n_yaw=4, goal_yaw=np.pi / 2)
CASES = {
    "height_bridge": (lambda: Terrain.height_bridge(), 14, {}),
    "stairs": (lambda: Terrain.stairs(), 16, {}),
    "hurdle": (lambda: Terrain.hurdle(), 10, {}),
    "turn": (lambda: Terrain.turn(), 12, YAW90),
    "slalom": (lambda: Terrain.slalom(), 14, {}),
    "random": (lambda: Terrain.random_heights(seed=3), 16, {}),
}


def entry(plan, ter):
    sup = [ter.support_fraction_rotated(x, th, G1_SOLE)
           for arr, yaw in ((plan.left, plan.yaw_left), (plan.right, plan.yaw_right)) for x, th in zip(arr, yaw)]
    dz = np.abs(plan.left[:, 2] - plan.right[:, 2])
    return dict(route=plan.route(ter), cost=float(plan.cost), solve_time_s=float(plan.solve_time),
                status=str(plan.status), gap=float(plan.gap), n_steps=int(plan.n_steps),
                n_binaries=int(plan.n_binaries), left=plan.left.tolist(), right=plan.right.tolist(),
                yaw_left=plan.yaw_left.tolist(), yaw_right=plan.yaw_right.tolist(),
                first_left=bool(plan.first_left), stone_left=plan.stone_left.tolist(),
                stone_right=plan.stone_right.tolist(),
                support_min=float(min(sup)), dz_feet_max=float(dz.max()),
                z_range=[float(min(plan.left[:, 2].min(), plan.right[:, 2].min())),
                         float(max(plan.left[:, 2].max(), plan.right[:, 2].max()))])


def _drake_stage2():
    g1 = Terrain.g1_course([1, 1, 1, 1])
    p = plan_footsteps(g1, 12, 0.64, 0.2, min_width=0.12, max_width=0.36, sole=G1_SOLE, solver="clarabel")
    return dict(cost=float(p.cost), time=float(p.solve_time), solved=True)


def _scip_stage2():
    """The stage 2 problem in the stage 3 model (flat, no yaw), solved with SCIP. The reach model of
    stage 3 (lens) differs from the box of stage 2, so the costs differ; only the times are compared."""
    g1 = Terrain.g1_course([1, 1, 1, 1])
    p = plan_footsteps_3d(g1, 12, G1_SOLE, time_limit=600)
    return dict(cost=float(p.cost), time=float(p.solve_time), solved=True)


def _drake_case(name):
    make, N, kw = CASES[name]
    t0 = time.perf_counter()
    try:
        p = plan_footsteps_3d(make(), N, G1_SOLE, backend="drake", max_nodes=3000, **kw)
        return dict(cost=float(p.cost), time=float(p.solve_time), solved=True)
    except (ValueError, RuntimeError) as ex:
        return dict(cost=None, time=float(time.perf_counter() - t0), solved=False, note=str(ex)[:100])


def _child(q, fn, args):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024 ** 3, 3 * 1024 ** 3))
    try:
        q.put(fn(*args))
    except MemoryError:
        q.put(dict(cost=None, time=None, solved=False, note="memory limit of 3 GB reached"))


def _limited(fn, timeout, *args):
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    t0 = time.perf_counter()
    pr = ctx.Process(target=_child, args=(q, fn, args))
    pr.start()
    pr.join(timeout)
    if pr.is_alive():
        pr.terminate()
        return dict(cost=None, time=float(timeout), solved=False, note=f"stopped after {timeout} s")
    if not q.empty():
        r = q.get()
        if r.get("time") is None:
            r["time"] = float(time.perf_counter() - t0)
        return r
    return dict(cost=None, time=float(time.perf_counter() - t0), solved=False,
                note="process ended without a result (memory limit of 3 GB)")


def main():
    out = {"plans": {}, "solvers": {}, "yaw": {}}
    for name, (make, N, kw) in CASES.items():
        ter = make()
        p = plan_footsteps_3d(ter, N, G1_SOLE, time_limit=1200, gap=1e-4 if not kw else 5e-3, **kw)
        out["plans"][name] = entry(p, ter) | dict(kw={k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()})
        e = out["plans"][name]
        print(f"{name:14s} N {N}  cost {e['cost']:.3f}  {e['solve_time_s']:.1f} s  {e['status']} gap {e['gap']:.4f}"
              f"  support {100 * e['support_min']:.0f} %  dz {e['dz_feet_max']:.2f}  {e['route']}", flush=True)
    # with and without yaw on the slalom and the turn
    for name, N in (("slalom", 14),):
        ter = Terrain.slalom()
        p = plan_footsteps_3d(ter, N, G1_SOLE, yaw_range=(-0.7, 0.7), n_yaw=4, time_limit=1200, gap=5e-3)
        out["yaw"]["slalom_with_yaw"] = entry(p, ter)
        print(f"slalom yaw     cost {p.cost:.3f}  {p.solve_time:.1f} s  {p.status} gap {p.gap:.4f}", flush=True)
    # solver comparison: Drake's branch and bound against SCIP on the same problems. Drake runs
    # in a child process with 3 GB of memory and 600 s, so that running out does not stop this script.
    out["solvers"]["stage2_A_drake"] = dict(cost=None, time=None, solved=False)
    r = _limited(_drake_stage2, 600)
    out["solvers"]["stage2_A_drake"] = r
    out["solvers"]["stage2_A_scip"] = _scip_stage2()
    for name in ("height_bridge", "stairs"):
        out["solvers"][f"{name}_drake"] = _limited(_drake_case, 600, name)
        out["solvers"][f"{name}_scip"] = dict(cost=out["plans"][name]["cost"],
                                              time=out["plans"][name]["solve_time_s"], solved=True)
        print(name, "drake:", out["solvers"][f"{name}_drake"], flush=True)
    json.dump(out, open(os.path.join(RES, "phase3.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
