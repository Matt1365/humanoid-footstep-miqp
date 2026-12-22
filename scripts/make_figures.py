"""Figures of the footstep plans, the planner experiments and the walking motion.

Reads results/*.json and results/walk_*.npz, writes PNG files to figures/.
    python scripts/make_figures.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fsplan import Terrain  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
LEFT, RIGHT = "#c0392b", "#1f5fa8"
STONE = {"initial": "#7fb58f", "goal": "#7a9cd0", "lateral": "#cfc6b6", "bridge": "#e3dccf"}
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.dpi": 100, "legend.frameon": False, "axes.titleweight": "regular",
})


def draw_terrain(ax, ter):
    for s in ter.stones:
        kind = s.name.split("_")[0]
        ax.add_patch(Rectangle(s.lower, s.width, s.height, facecolor=STONE.get(kind, "#ddd"),
                               edgecolor="#555", lw=1.0, zorder=1))
    lo, hi = ter.bounds()
    ax.set_xlim(lo[0] - 0.1 * (hi[0] - lo[0]) / 3, hi[0] + 0.05)
    ax.set_ylim(lo[1] - 0.05, hi[1] + 0.05)
    ax.set_aspect("equal")


def draw_plan(ax, ter, plan, numbers=True, ms=9):
    L, R = np.array(plan["left"]), np.array(plan["right"])
    for arr, col, lab in ((L, LEFT, "left foot"), (R, RIGHT, "right foot")):
        moved = [0] + [t for t in range(1, len(arr)) if np.linalg.norm(arr[t] - arr[t - 1]) > 0.01]
        pts = arr[moved]
        ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=1.4, alpha=0.6, zorder=2)
        ax.plot(pts[:, 0], pts[:, 1], "o", color=col, ms=ms, mec="white", mew=1.2, zorder=3, label=lab)
        if numbers:
            for t in moved[1:]:
                ax.annotate(str(t), arr[t], xytext=(5, 5), textcoords="offset points",
                            fontsize=10, color=col, zorder=4)


def fig_course_plans(plans):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, name, title in zip(axes, ("course_A", "course_B"),
                               ("Terrain A: full bridge", "Terrain B: last bridge stone missing")):
        p = plans[name]
        ter = Terrain.bridge(p["bridge"], scale=p["setup"]["scale"])
        draw_terrain(ax, ter)
        draw_plan(ax, ter, p)
        ax.set_title(f"{title}\ncost {p['cost']:.2f} m², {p['n_moves']} moves, solved in {p['solve_time_s']:.1f} s",
                     loc="left")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(os.path.join(FIG, "plans_course.png"))
    plt.close(fig)


def fig_robot_plans(plans):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.6))
    for row, setup, rowtitle in ((0, "robot_square", "square reach (course model)"),
                                 (1, "robot", "stance-width band (biped model)")):
        for col, t in enumerate("AB"):
            p = plans[f"{setup}_{t}"]
            ter = Terrain.bridge(p["bridge"], scale=p["setup"]["scale"])
            ax = axes[row, col]
            draw_terrain(ax, ter)
            draw_plan(ax, ter, p, ms=8)
            L, R = np.array(p["left"]), np.array(p["right"])
            cross = np.flatnonzero(L[:, 1] - R[:, 1] < 0.05)
            for k in cross:
                ax.plot(*L[k], marker="o", ms=18, mfc="none", mec="#e67e22", mew=2.2, zorder=5)
            ax.set_title(f"Terrain {t}, {rowtitle}\nroute: {' > '.join(n.split('_')[0] if n.startswith('bridge') else n for n in _dedup(p['route']))}"
                         f", {len(cross)} crossings", loc="left", fontsize=13)
            if row == 1:
                ax.set_xlabel("x (m)")
            if col == 0:
                ax.set_ylabel("y (m)")
    axes[0, 0].plot([], [], marker="o", ms=14, mfc="none", mec="#e67e22", mew=2.2, ls="none",
                    label="left foot not left of right foot (crossing)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.0)
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    fig.savefig(os.path.join(FIG, "plans_robot_reach_models.png"))
    plt.close(fig)


def _dedup(names):
    out = []
    for n in names:
        k = n.split("_")[0] if n.startswith("bridge") else n
        if not out or out[-1] != k:
            out.append(k)
    return out


def fig_span_sweep(exp):
    sw = exp["step_span_sweep"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    cols = {"bridge": "#2e86c1", "lateral": "#b9770e", "none": "#7f8c8d"}
    for s in sw:
        kind = "none" if not s["feasible"] else ("bridge" if s["uses_bridge"] else "lateral")
        y = s["cost"] if s["feasible"] else 0
        ax.bar(s["step_span"], y if s["feasible"] else 0.15, width=0.035, color=cols[kind],
               hatch=None if s["feasible"] else "//", edgecolor="white" if s["feasible"] else "#7f8c8d")
    hs = [Patch(facecolor=cols["bridge"], label="crosses the bridge"),
          Patch(facecolor=cols["lateral"], label="detours over the lateral stone"),
          Patch(facecolor=cols["none"], label="no plan exists (bar height arbitrary)")]
    ax.legend(handles=hs, loc="upper right")
    ax.set_xlabel("step span s (m)")
    ax.set_ylabel("optimal cost (m²)")
    ax.set_title(f"Terrain A, {sw[0]['n_steps']} steps: the bridge needs s ≥ 0.60 m", loc="left")
    fig.savefig(os.path.join(FIG, "step_span_sweep.png"))
    plt.close(fig)


def fig_scaling(exp):
    sc = exp["scaling"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for t, col, mk in (("A", "#2e86c1", "o"), ("B", "#b9770e", "s")):
        rows = [r for r in sc if r["terrain"] == t]
        nb = [r["n_binaries"] for r in rows]
        ts = [r["solve_time_s"] for r in rows]
        ax.semilogy(nb, ts, "-" + mk, color=col, ms=8, lw=2, label=f"terrain {t}")
        for r in rows:
            if not r["feasible"]:
                ax.plot(r["n_binaries"], r["solve_time_s"], mk, ms=11, mfc="white", mec=col, mew=2)
    for r in sc:
        if r["terrain"] == "B":
            ax.annotate(f"N={r['n_steps']}", (r["n_binaries"], r["solve_time_s"]), xytext=(8, -14),
                        textcoords="offset points", fontsize=10, color="#555")
    ax.plot([], [], "o", ms=10, mfc="white", mec="#555", mew=2, label="infeasible (horizon too short)")
    ax.set_xlabel("number of binary variables 2(N+1)n + 1")
    ax.set_ylabel("solve time (s)")
    ax.set_title("On terrain B the solve time grows about 2.5 times per added step", loc="left")
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(FIG, "solve_time_scaling.png"))
    plt.close(fig)


def fig_no_sum_to_one(plans, exp):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, p, title in ((axes[0], plans["course_B"], "with one stone per foot"),
                         (axes[1], exp["no_sum_to_one"], "without the sum-to-one constraint")):
        ter = Terrain.bridge([1, 1, 1, 0])
        draw_terrain(ax, ter)
        draw_plan(ax, ter, p)
        pts = np.vstack([p["left"], p["right"]])
        off = [x for x in pts if not any(s.contains(x, tol=1e-3) for s in ter.stones)]
        for x in off:
            ax.plot(*x, marker="X", ms=18, color="#e67e22", zorder=6)
        ax.set_title(f"Terrain B {title}\ncost {p['cost']:.2f} m², {len(off)} footholds off the stones", loc="left")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[1].plot([], [], "X", ms=14, color="#e67e22", ls="none", label="foot in the gap")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(os.path.join(FIG, "no_sum_to_one.png"))
    plt.close(fig)


def fig_walking(name, plans):
    """Walking motion of stage 2: G1 course, whole sole on the stone."""
    from fsplan.humanoid import G1_SOLE
    z = np.load(os.path.join(RES, f"walk_{name}.npz"))
    p = json.load(open(os.path.join(RES, "phase2.json")))[f"sole_{name}"]
    ter = Terrain.g1_course(p["bridge"])
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.55, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    draw_terrain(ax, ter)
    draw_soles(ax, p, G1_SOLE)
    ax.set_xlim(-0.35, 2.4)
    ax.plot(*z["zmp_ref"].T, color="#7d3c98", lw=1.6, ls="--", label="ZMP reference", zorder=4)
    ax.plot(*z["zmp"].T, color="#7d3c98", lw=1.0, alpha=0.9, label="ZMP of the CoM path", zorder=4)
    ax.plot(*z["com"].T, color="black", lw=2.4, label="centre of mass (LIPM)", zorder=5)
    ax.set_title(f"Terrain {name}: walking motion of the G1 over the planned footsteps", loc="left")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    h, l = ax.get_legend_handles_labels()
    h += [Patch(facecolor=LEFT, alpha=0.55), Patch(facecolor=RIGHT, alpha=0.55)]
    l += ["left sole", "right sole"]
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, fontsize=11)
    for k, lab in enumerate("xy"):
        a = fig.add_subplot(gs[1, k])
        t = z["t"]
        sup = z["support"]
        for s, col in (("L", LEFT), ("R", RIGHT)):
            on = sup == s
            a.fill_between(t, 0, 1, where=on, color=col, alpha=0.08, transform=a.get_xaxis_transform(), lw=0)
        a.plot(t, z["zmp_ref"][:, k], "--", color="#7d3c98", lw=1.6, label="ZMP reference")
        a.plot(t, z["com"][:, k], color="black", lw=2.2, label="CoM (LIPM)")
        a.plot(t, z["com_multibody"][:, k], ":", color="#27ae60", lw=2.2, label="CoM of the G1 model")
        a.plot(t, z["foot_L"][:, k], color=LEFT, lw=1.2, alpha=0.8, label="left foot")
        a.plot(t, z["foot_R"][:, k], color=RIGHT, lw=1.2, alpha=0.8, label="right foot")
        a.set_xlabel("time (s)")
        a.set_ylabel(f"{lab} (m)")
        if k == 0:
            a.legend(loc="upper left", fontsize=10)
        a.set_title(f"{lab} over time (shading: single support)", loc="left", fontsize=13)
    fig.savefig(os.path.join(FIG, f"walking_{name}.png"))
    plt.close(fig)


def fig_checks(walk):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, col in (("A", "#2e86c1"), ("B", "#b9770e")):
        z = np.load(os.path.join(RES, f"walk_{name}.npz"))
        axes[0].semilogy(z["t"], np.maximum(z["foot_pos_err"] * 1000, 1e-6), color=col, lw=1.3, label=f"terrain {name}")
        tilt = z["foot_tilt_deg"].max(axis=1)
        axes[1].plot(z["t"], tilt, color=col, lw=1.4, label=f"terrain {name}")
        e = np.linalg.norm(z["com_multibody"][:, :2] - z["com"], axis=1) * 1000
        axes[2].plot(z["t"], e, color=col, lw=1.6, label=f"terrain {name}")
    axes[1].axhline(15, color="#6B6B6B", ls="--", lw=1.2)
    axes[1].text(0.2, 14.0, "G1 ankle roll limit 15°", color="#6B6B6B", fontsize=11, va="top")
    axes[1].set_ylim(-0.5, 17)
    axes[0].set_title("Foot position error of the IK", loc="left")
    axes[0].set_ylabel("larger of both feet (mm)")
    axes[1].set_title("Foot tilt (non-zero only in swing)", loc="left")
    axes[1].set_ylabel("larger of both feet (deg)")
    axes[2].set_title("CoM of the G1 minus LIPM CoM", loc="left")
    axes[2].set_ylabel("horizontal distance (mm)")
    for a in axes:
        a.set_xlabel("time (s)")
        a.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "kinematic_checks.png"))
    plt.close(fig)


def draw_soles(ax, plan, sole, ms=None):
    xb, xf, hw = sole
    for arr, col, lab in ((np.array(plan["left"]), LEFT, "left sole"), (np.array(plan["right"]), RIGHT, "right sole")):
        seen = set()
        for k, x in enumerate(arr):
            key = (round(x[0], 3), round(x[1], 3))
            if key in seen:
                continue
            seen.add(key)
            ax.add_patch(Rectangle((x[0] - xb, x[1] - hw), xb + xf, 2 * hw, facecolor=col, alpha=0.55,
                                   edgecolor=col, lw=1.2, zorder=3))
            ax.plot(*x, "o", color="black", ms=3, zorder=4)


def fig_phase2(P2, sole):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.4))
    for row, kind, rowtitle in ((0, "point", "point foot"), (1, "sole", "whole sole on the stone")):
        for col, t in enumerate("AB"):
            p = P2[f"{kind}_{t}"]
            ter = Terrain.g1_course(p["bridge"])
            ax = axes[row, col]
            draw_terrain(ax, ter)
            draw_soles(ax, p, sole)
            ax.set_xlim(-0.35, 2.4)
            ax.set_title(f"Terrain {t}, {rowtitle}: {p['n_partial']} of {len(p['support'])} soles partly "
                         f"off a stone\nlowest support {100 * p['support_min']:.0f} %, cost {p['cost']:.2f} m²",
                         loc="left", fontsize=13)
            if row == 1:
                ax.set_xlabel("x (m)")
            if col == 0:
                ax.set_ylabel("y (m)")
    hs = [Patch(facecolor=LEFT, alpha=0.55, label="left sole"), Patch(facecolor=RIGHT, alpha=0.55, label="right sole")]
    fig.tight_layout(h_pad=1.0)
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(os.path.join(FIG, "phase2_soles_on_g1_course.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    groups = [("stage1_A", "stage 1\nterrain A"), ("stage1_B", "stage 1\nterrain B"),
              ("point_A", "point foot\nterrain A"), ("point_B", "point foot\nterrain B"),
              ("sole_A", "sole constraint\nterrain A"), ("sole_B", "sole constraint\nterrain B")]
    cols = ["#b9770e", "#b9770e", "#7f8c8d", "#7f8c8d", "#2e86c1", "#2e86c1"]
    rng = np.random.default_rng(1)
    for i, ((k, lab), c) in enumerate(zip(groups, cols)):
        v = 100 * np.array(P2[k]["support"])
        ax.plot(i + rng.uniform(-0.15, 0.15, len(v)), v, "o", color=c, ms=7, alpha=0.75, mec="white", mew=0.6)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="black", lw=2.2)
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylabel("sole area on a stone (%)")
    ax.set_ylim(0, 108)
    ax.axhline(100, color="#6B6B6B", lw=1, ls="--")
    ax.set_title("Share of the G1 sole that stands on a stone, every planned foothold (bar: median)", loc="left")
    fig.savefig(os.path.join(FIG, "phase2_support_fraction.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    plans = json.load(open(os.path.join(RES, "plans.json")))
    exp = json.load(open(os.path.join(RES, "experiments.json")))
    fig_course_plans(plans)
    fig_robot_plans(plans)
    fig_span_sweep(exp)
    fig_scaling(exp)
    fig_no_sum_to_one(plans, exp)
    walk = {}
    for n in "AB":
        if os.path.exists(os.path.join(RES, f"walk_{n}.npz")):
            fig_walking(n, plans)
            walk[n] = True
    if walk:
        fig_checks(walk)
    if os.path.exists(os.path.join(RES, "phase2.json")):
        from fsplan.humanoid import G1_SOLE
        fig_phase2(json.load(open(os.path.join(RES, "phase2.json"))), G1_SOLE)
    print("figures written to", FIG)
