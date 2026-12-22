"""Footstep plans for the benchmark terrains and the planner experiments.

Writes results/plans.json and results/experiments.json.
    python scripts/run_experiments.py            all experiments
    python scripts/run_experiments.py --fast     short version (used in CI)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fsplan import Terrain, plan_footsteps  # noqa: E402

RES = os.path.join(ROOT, "results")
COURSE = dict(scale=1.0, n_steps=8, step_span=0.8, foot_offset=0.2)
ROBOT = dict(scale=0.6, n_steps=10, step_span=0.48, foot_offset=0.2, min_width=0.12, max_width=0.36)
TERRAINS = {"A": [1, 1, 1, 1], "B": [1, 1, 1, 0]}


def plan_dict(plan, terrain):
    sl, sr = plan.step_lengths()
    return dict(left=plan.left.round(4).tolist(), right=plan.right.round(4).tolist(),
                stone_left=[terrain[i].name for i in plan.stone_left],
                stone_right=[terrain[i].name for i in plan.stone_right],
                first_left=plan.first_left, cost=round(plan.cost, 5),
                solve_time_s=round(plan.solve_time, 3), n_binaries=plan.n_binaries,
                route=plan.route(terrain), max_step=round(float(max(sl.max(), sr.max())), 4),
                n_moves=int(np.sum(sl > 0.01) + np.sum(sr > 0.01)),
                crossings=int(np.sum(plan.left[:, 1] - plan.right[:, 1] < 0.05)))


def main(fast=False):
    os.makedirs(RES, exist_ok=True)
    plans = {}
    robot_square = {k: v for k, v in ROBOT.items() if k not in ("min_width", "max_width")}
    for setup_name, setup in (("course", COURSE), ("robot_square", robot_square), ("robot", ROBOT)):
        for tname, bridge in TERRAINS.items():
            ter = Terrain.bridge(bridge, scale=setup["scale"])
            p = plan_footsteps(ter, setup["n_steps"], setup["step_span"], setup["foot_offset"],
                               min_width=setup.get("min_width"), max_width=setup.get("max_width"))
            plans[f"{setup_name}_{tname}"] = dict(setup=setup, bridge=bridge, **plan_dict(p, ter))
            print(f"{setup_name} {tname}: route {p.route(ter)}  cost {p.cost:.3f}  {p.solve_time:.2f} s"
                  f"  crossings {plans[f'{setup_name}_{tname}']['crossings']}")
    json.dump(plans, open(os.path.join(RES, "plans.json"), "w"), indent=1)

    exp = {}
    # 1. kinematic limit: route against the step span, with a horizon long enough
    #    for the slow detour (12 steps), so that infeasibility comes from the reach alone
    spans = np.round(np.arange(0.40, 0.81, 0.10 if fast else 0.05), 3)
    n_sweep = 10 if fast else 12
    sweep = []
    ter = Terrain.bridge(TERRAINS["A"])
    for s in spans:
        try:
            p = plan_footsteps(ter, n_sweep, float(s), COURSE["foot_offset"])
            sweep.append(dict(step_span=float(s), n_steps=n_sweep, feasible=True, route=p.route(ter),
                              cost=p.cost, n_moves=plan_dict(p, ter)["n_moves"],
                              uses_bridge=any(n.startswith("bridge") for n in p.route(ter)),
                              solve_time_s=p.solve_time))
        except ValueError:
            sweep.append(dict(step_span=float(s), n_steps=n_sweep, feasible=False))
        print("span", s, sweep[-1].get("route", "infeasible"))
    exp["step_span_sweep"] = sweep

    # 2. solve time against the horizon (number of binaries)
    horizons = [6, 8, 10] if fast else [6, 7, 8, 9, 10, 11, 12]
    scaling = []
    for tname in ("A", "B"):
        ter = Terrain.bridge(TERRAINS[tname])
        for n in horizons:
            t0 = time.perf_counter()
            try:
                p = plan_footsteps(ter, n, COURSE["step_span"], COURSE["foot_offset"])
                ok, cost = True, p.cost
            except ValueError:
                ok, cost = False, None
            scaling.append(dict(terrain=tname, n_steps=n, n_binaries=2 * (n + 1) * len(ter) + 1,
                                feasible=ok, cost=cost, solve_time_s=time.perf_counter() - t0))
            print("scaling", tname, n, scaling[-1]["feasible"], round(scaling[-1]["solve_time_s"], 2))
    exp["scaling"] = scaling

    # 3. without the one-stone-per-foot constraint
    ter = Terrain.bridge(TERRAINS["B"])
    p = plan_footsteps(ter, COURSE["n_steps"], COURSE["step_span"], COURSE["foot_offset"],
                       one_stone_per_foot=False)
    off = [bool(not any(s.contains(x) for s in ter.stones)) for x in np.vstack([p.left, p.right])]
    exp["no_sum_to_one"] = dict(plan_dict(p, ter), feet_off_stones=int(sum(off)))
    print("no sum-to-one: feet off the stones:", sum(off), "cost", round(p.cost, 3))

    # 4. effect of the big-M value on solve time
    bigm = []
    for scale_m in ([1.0, 10.0] if fast else [1.0, 3.0, 10.0, 100.0]):
        ter = Terrain.bridge(TERRAINS["B"])
        M = ter.big_m() * scale_m
        t0 = time.perf_counter()
        try:
            p = plan_footsteps(ter, COURSE["n_steps"], COURSE["step_span"], COURSE["foot_offset"], big_m=M)
            bigm.append(dict(factor=scale_m, M=M.round(3).tolist(), solved=True, cost=p.cost,
                             solve_time_s=p.solve_time))
        except (RuntimeError, ValueError) as e:
            bigm.append(dict(factor=scale_m, M=M.round(3).tolist(), solved=False, error=str(e)[:120],
                             solve_time_s=time.perf_counter() - t0))
        print("big-M x", scale_m, bigm[-1].get("solved"), round(bigm[-1]["solve_time_s"], 2), "s")
    exp["big_m"] = bigm
    json.dump(exp, open(os.path.join(RES, "experiments.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
