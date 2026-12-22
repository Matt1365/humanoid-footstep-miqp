"""Stage 2: the whole sole on the stone.

Compares, for every planned foothold, the share of the G1 sole that lies on a stone:
  stage 1 plans    point foot on the scaled benchmark course (as in stage 1)
  point foot       point foot on the G1 course (stones sized for the sole)
  sole constraint  whole sole constrained to the stone on the G1 course
Writes results/phase2.json.
    python scripts/run_phase2.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fsplan import Terrain, plan_footsteps  # noqa: E402
from fsplan.humanoid import G1_SOLE  # noqa: E402

RES = os.path.join(ROOT, "results")
TERRAINS = {"A": [1, 1, 1, 1], "B": [1, 1, 1, 0]}
STAGE1 = dict(n_steps=10, step_span=0.48, foot_offset=0.2, min_width=0.12, max_width=0.36)
G1 = dict(step_span=0.64, foot_offset=0.2, min_width=0.12, max_width=0.36, solver="clarabel")
N_STEPS = {"A": 12, "B": 16}


def entry(plan, ter):
    pts = np.vstack([plan.left, plan.right])
    sf = [ter.support_fraction(x, G1_SOLE) for x in pts]
    return dict(route=plan.route(ter), cost=float(plan.cost), solve_time_s=float(plan.solve_time),
                n_steps=int(plan.n_steps), n_binaries=int(plan.n_binaries),
                left=plan.left.tolist(), right=plan.right.tolist(),
                support=sf, support_min=float(min(sf)), n_partial=int(sum(v < 0.999 for v in sf)))


def main():
    out = {}
    for t, br in TERRAINS.items():
        ter = Terrain.bridge(br, scale=0.6)
        out[f"stage1_{t}"] = entry(plan_footsteps(ter, **STAGE1), ter) | dict(bridge=br, terrain="scaled course")
        g = Terrain.g1_course(br)
        out[f"point_{t}"] = entry(plan_footsteps(g, N_STEPS[t], **G1), g) | dict(bridge=br, terrain="G1 course")
        out[f"sole_{t}"] = entry(plan_footsteps(g, N_STEPS[t], sole=G1_SOLE, **G1), g) | dict(bridge=br, terrain="G1 course")
        for k in ("stage1", "point", "sole"):
            e = out[f"{k}_{t}"]
            print(f"{k:7s} {t}: cost {e['cost']:.3f}  {e['solve_time_s']:.1f} s  min support {e['support_min']:.2f}"
                  f"  partial {e['n_partial']}/{len(e['support'])}  {e['route']}", flush=True)
    # first-order relaxations (OSQP) against interior point (Clarabel) on the sole problem
    g = Terrain.g1_course(TERRAINS["A"])
    e = entry(plan_footsteps(g, N_STEPS["A"], sole=G1_SOLE, **(G1 | dict(solver="osqp"))), g)
    out["sole_A_osqp"] = e
    print(f"osqp    A: cost {e['cost']:.3f}  {e['solve_time_s']:.1f} s  min support {e['support_min']:.3f}")
    json.dump(out, open(os.path.join(RES, "phase2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
