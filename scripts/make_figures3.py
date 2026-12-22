"""Figures of stage 3 (heights, stairs, bar, turn, slalom, random field).
    python scripts/make_figures3.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fsplan.humanoid import G1_SOLE  # noqa: E402
from run_phase3 import CASES  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
LEFT, RIGHT = "#c0392b", "#1f5fa8"
CMAP = plt.get_cmap("YlOrBr")
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
TITLES = {"height_bridge": "Bridge with stones at different heights", "stairs": "Stairs up and down (7 cm rise)",
          "hurdle": "Bar of 10 cm to step over", "turn": "Turn left by 90 degrees",
          "slalom": "Slalom: left and back to the right", "random": "Random stones at random heights"}


def sole_poly(p, th):
    xb, xf, hw = G1_SOLE
    c = np.array([[-xb, -hw], [xf, -hw], [xf, hw], [-xb, hw]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return p[:2] + c @ R.T


def draw_course(ax, ter, plan, norm):
    for st in ter.stones:
        ax.add_patch(Rectangle(st.lower, st.width, st.height, facecolor=CMAP(norm(st.z)), edgecolor="#555",
                               lw=1.0, zorder=1))
        if st.z > 0:
            ax.text(*st.center, f"{100 * st.z:.0f}", ha="center", va="center", fontsize=9, color="#333", zorder=2)
    for c, size, ztop in ter.obstacles:
        ax.add_patch(Rectangle(c - size / 2, *size, facecolor="#9e4a38", edgecolor="#5b2a20", zorder=1))
    for arr, yaw, col in ((plan["left"], plan["yaw_left"], LEFT), (plan["right"], plan["yaw_right"], RIGHT)):
        seen = set()
        for p, th in zip(np.array(arr), yaw):
            key = (round(p[0], 3), round(p[1], 3), round(th, 3))
            if key in seen:
                continue
            seen.add(key)
            ax.add_patch(Polygon(sole_poly(p, th), closed=True, facecolor=col, alpha=0.6, edgecolor=col, zorder=3))
    lo, hi = ter.bounds()
    ax.set_xlim(lo[0] - 0.05, hi[0] + 0.05)
    ax.set_ylim(lo[1] - 0.05, hi[1] + 0.05)
    ax.set_aspect("equal")


def fig_plans(P3):
    norm = Normalize(0, 0.26)
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    for ax, name in zip(axes.ravel(), CASES):
        ter = CASES[name][0]()
        e = P3["plans"][name]
        draw_course(ax, ter, e, norm)
        ax.set_title(f"{TITLES[name]}\n{e['n_steps']} steps, cost {e['cost']:.2f}, {e['solve_time_s']:.0f} s",
                     loc="left", fontsize=13)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.5, pad=0.02)
    cb.set_label("stone height (m); labels in cm")
    fig.savefig(os.path.join(FIG, "stage3_plans.png"))
    plt.close(fig)


def fig_profiles():
    fig, axes = plt.subplots(3, 1, figsize=(14, 11))
    for ax, name in zip(axes, ("stairs", "height_bridge", "hurdle")):
        ter = CASES[name][0]()
        z = np.load(os.path.join(RES, f"walk3_{name}.npz"))
        # terrain profile along x at the y of each foot
        xs = np.linspace(*ter.bounds()[0][:1], 2)
        lo, hi = ter.bounds()
        xs = np.linspace(lo[0], hi[0], 800)
        for y0, col, lab, foot in ((z["foot_L"][0, 1], LEFT, "left foot", "foot_L"),
                                   (z["foot_R"][0, 1], RIGHT, "right foot", "foot_R")):
            ax.plot(z[foot][:, 0], z[foot][:, 2] - 0.033, color=col, lw=1.8, label=f"{lab} (sole)")
        prof = np.array([ter.height_at(np.array([x, 0.0])) for x in xs], dtype=float)
        prof_l = np.array([ter.height_at(np.array([x, z["foot_L"][0, 1]])) for x in xs], dtype=float)
        ax.fill_between(xs, -0.05, np.nan_to_num(prof_l, nan=-0.05), color="#d9cbb3", step="mid", label="terrain")
        ax.plot(z["com"][:, 0], z["com"][:, 2] - 0.45, color="black", lw=2.2, label="CoM height − 0.45 m")
        ax.set_ylim(-0.05, max(0.5, np.nanmax(z["foot_L"][:, 2]) + 0.05))
        ax.set_xlim(lo[0], hi[0])
        ax.set_title(TITLES[name] + ": side view of the foot paths", loc="left")
        ax.set_ylabel("z (m)")
        clr = z["clearance"][np.isfinite(z["clearance"])]
        ax.text(0.99, 0.92, f"smallest clearance of a swing sole: {100 * clr.min():.1f} cm", transform=ax.transAxes,
                ha="right", fontsize=12)
    axes[-1].set_xlabel("x (m)")
    axes[0].legend(loc="upper left", ncol=4, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "stage3_profiles.png"))
    plt.close(fig)


def fig_yaw(P3):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    e = P3["plans"]["turn"]
    t = np.arange(len(e["yaw_left"]))
    axes[0].step(t, np.degrees(e["yaw_left"]), where="post", color=LEFT, lw=2, label="left foot")
    axes[0].step(t, np.degrees(e["yaw_right"]), where="post", color=RIGHT, lw=2, label="right foot")
    axes[0].set_xlabel("step t"); axes[0].set_ylabel("foot yaw (deg)")
    axes[0].set_title("Turn: yaw of the feet, one foot turns per step", loc="left")
    axes[0].legend(loc="upper left")
    z = np.load(os.path.join(RES, "walk3_turn.npz"))
    axes[1].plot(z["t"], np.degrees(z["yaw_L"]), color=LEFT, lw=1.6, label="left foot")
    axes[1].plot(z["t"], np.degrees(z["yaw_R"]), color=RIGHT, lw=1.6, label="right foot")
    axes[1].plot(z["t"], np.degrees(0.5 * (z["yaw_L"] + z["yaw_R"])), color="black", lw=2.2, ls="--", label="pelvis")
    axes[1].set_xlabel("time (s)"); axes[1].set_ylabel("yaw (deg)")
    axes[1].set_title("Turn: yaw over the walk", loc="left")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "stage3_turn_yaw.png"))
    plt.close(fig)


def fig_solvers(P3):
    S = P3["solvers"]
    rows = [("stage 2 course A", "stage2_A_drake", "stage2_A_scip"), ("height bridge", "height_bridge_drake", "height_bridge_scip"),
            ("stairs", "stairs_drake", "stairs_scip")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(rows))
    for i, (lab, kd, ks) in enumerate(rows):
        d = S[kd]
        ax.bar(i - 0.18, d["time"], 0.34, color="#7f8c8d" if d["solved"] else "white", edgecolor="#7f8c8d",
               hatch=None if d["solved"] else "//")
        if not d["solved"]:
            ax.text(i - 0.18, d["time"] * 1.15, "no plan", ha="center", fontsize=11)
        if ks:
            ax.bar(i + 0.18, S[ks]["time"], 0.34, color="#2e86c1")
    ax.bar([], [], color="#7f8c8d", label="Drake branch and bound (Clarabel)")
    ax.bar([], [], color="#2e86c1", label="SCIP branch and cut")
    ax.set_yscale("log")
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylabel("solve time (s)")
    ax.set_title("Solvers on footstep MIQPs (hatched: no plan within 3000 nodes or 3 GB)", loc="left",
                 fontsize=13)
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(FIG, "stage3_solvers.png"))
    plt.close(fig)


if __name__ == "__main__":
    P3 = json.load(open(os.path.join(RES, "phase3.json")))
    fig_plans(P3)
    fig_solvers(P3)
    if os.path.exists(os.path.join(RES, "walk3_stairs.npz")):
        fig_profiles()
    if os.path.exists(os.path.join(RES, "walk3_turn.npz")):
        fig_yaw(P3)
    print("stage 3 figures written")
