"""Whole-body walking of the Unitree G1 along the planned footsteps, rendered with MuJoCo.

For terrains A and B at robot scale: plan, LIPM walking motion, inverse kinematics,
then an MP4 video, a GIF for the README and a still overview.
    MUJOCO_GL=egl python scripts/render_walk.py            (MUJOCO_GL=glfw on a desktop)
"""
import argparse
import json
import os
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fsplan import Terrain, plan_footsteps  # noqa: E402
from fsplan.humanoid import FOOT_Z, G1_SOLE, G1Kinematics, joint_trajectory, scene_xml  # noqa: E402
from fsplan.walking import Gait, walking_motion  # noqa: E402

MEDIA = os.path.join(ROOT, "media")
RES = os.path.join(ROOT, "results")
# G1 course: stones sized for the G1 sole, whole sole constrained to the stone
G1 = dict(step_span=0.64, foot_offset=0.2, min_width=0.12, max_width=0.36, sole=G1_SOLE, solver="clarabel")
N_STEPS = {"A": 12, "B": 16}
TERRAINS = {"A": [1, 1, 1, 1], "B": [1, 1, 1, 0]}
LEFT_RGBA = np.array([0.85, 0.25, 0.20, 0.9])
RIGHT_RGBA = np.array([0.15, 0.40, 0.85, 0.9])


def add_marker(scn, pos, size, rgba, kind=mujoco.mjtGeom.mjGEOM_BOX):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def footprints(scn, plan, upto=None):
    """Thin coloured pads at the planned foot positions (left red, right blue)."""
    seen = set()
    for t in range(plan.n_steps + 1 if upto is None else upto + 1):
        for arr, rgba in ((plan.left, LEFT_RGBA), (plan.right, RIGHT_RGBA)):
            key = (round(arr[t, 0], 3), round(arr[t, 1], 3), tuple(rgba))
            if key in seen:
                continue
            seen.add(key)
            xb, xf, hw = G1_SOLE
            add_marker(scn, [arr[t, 0] + (xf - xb) / 2, arr[t, 1], 0.003], [(xb + xf) / 2, hw, 0.003], rgba)


def top_view(r, m, d, q, plan, lo, hi, name):
    """Top view from far away with a narrow field of view, close to orthographic, so the
    tall robot is not shifted against the stones below it by perspective."""
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    fovy = m.vis.global_.fovy
    m.vis.global_.fovy = 8.0
    span = max((hi[0] - lo[0]) * 720 / 1280, hi[1] - lo[1]) + 0.25
    cam.lookat[:] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0]
    cam.distance = span / (2 * np.tan(np.radians(4.0)))
    cam.azimuth, cam.elevation = 90, -89.9
    r.update_scene(d, cam, mujoco.MjvOption())
    footprints(r.scene, plan)
    imageio.imwrite(os.path.join(MEDIA, f"g1_top_terrain_{name}.png"), r.render())
    m.vis.global_.fovy = fovy


def render(name, fast=False, size=(1280, 720)):
    ter = Terrain.g1_course(TERRAINS[name])
    plan = plan_footsteps(ter, N_STEPS[name], **G1)
    motion = walking_motion(plan, Gait(), foot_z=FOOT_Z)
    kin = G1Kinematics(scene_xml(ter))
    qs, ik_err, pelvis_z = joint_trajectory(kin, motion)
    m, d = kin.model, kin.data

    # multibody centre of mass along the motion (checks the LIPM assumption)
    com_mb, pos_err, tilt = [], [], []
    for k, q in enumerate(qs):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        com_mb.append(d.subtree_com[kin.pelvis].copy())
        pe, tl = [], []
        for f, tg in (("left", motion.foot_L[k]), ("right", motion.foot_R[k])):
            i = kin.site[f]
            pe.append(np.linalg.norm(tg - d.site_xpos[i]))
            Rr = kin.site_R0[f].T @ d.site_xmat[i].reshape(3, 3)
            tl.append(np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))))
        pos_err.append(max(pe)); tilt.append(tl)
    com_mb, pos_err, tilt = np.array(com_mb), np.array(pos_err), np.array(tilt)
    stance = np.stack([motion.foot_L[:, 2] < FOOT_Z + 2e-3, motion.foot_R[:, 2] < FOOT_Z + 2e-3], 1)
    np.savez_compressed(os.path.join(RES, f"walk_{name}.npz"), t=motion.t, com=motion.com,
                        zmp_ref=motion.zmp_ref, zmp=motion.zmp, foot_L=motion.foot_L,
                        foot_R=motion.foot_R, support=motion.support, qpos=qs, ik_err=ik_err, pelvis_z=pelvis_z, foot_pos_err=pos_err, foot_tilt_deg=tilt, stance=stance,
                        com_multibody=com_mb)

    W, H = size
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()
    stride = 3                                   # 0.03 s per frame
    frames = []
    lookat = np.array([qs[0][0], qs[0][1], 0.45])
    for k in range(0, len(qs), stride * (4 if fast else 1)):
        d.qpos[:] = qs[k]
        mujoco.mj_forward(m, d)
        lookat = 0.9 * lookat + 0.1 * np.array([d.qpos[0], d.qpos[1], 0.45])
        if k == 0:
            lookat = np.array([d.qpos[0], d.qpos[1], 0.45])
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = 2.4, 215, -17
        r.update_scene(d, cam, opt)
        footprints(r.scene, plan)
        frames.append(r.render())
    mp4 = os.path.join(MEDIA, f"g1_walk_terrain_{name}.mp4")
    imageio.mimwrite(mp4, frames, fps=1 / (stride * motion.gait.dt), quality=8, macro_block_size=8)
    gif_frames = [Image.fromarray(f).resize((640, 360), Image.LANCZOS) for f in frames[::2]]
    gif_frames[0].save(os.path.join(MEDIA, f"g1_walk_terrain_{name}.gif"), save_all=True,
                       append_images=gif_frames[1:], duration=int(1000 * 2 * stride * motion.gait.dt),
                       loop=0, optimize=False)

    # overview stills: oblique view with the whole plan, and a top view
    lo, hi = ter.bounds()
    stills = []
    for k in (int(0.35 * len(qs)), int(0.7 * len(qs))):
        d.qpos[:] = qs[k]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.2]
        cam.distance, cam.azimuth, cam.elevation = 3.4, 235, -32
        r.update_scene(d, cam, opt)
        footprints(r.scene, plan)
        stills.append(r.render())
    imageio.imwrite(os.path.join(MEDIA, f"g1_overview_terrain_{name}.png"), np.concatenate(stills, axis=1))
    top_view(r, m, d, qs[-1], plan, lo, hi, name)
    summary = dict(route=plan.route(ter), duration_s=float(motion.t[-1]), frames=len(frames),
                   support_fraction_min=float(min(ter.support_fraction(x, G1_SOLE) for x in np.vstack([plan.left, plan.right]))),
                   n_steps=int(plan.n_steps), cost=float(plan.cost), solve_time_s=float(plan.solve_time),
                   ik_residual_max=float(ik_err.max()), ik_residual_median=float(np.median(ik_err)), foot_pos_err_max=float(pos_err.max()), stance_foot_tilt_max_deg=float(tilt[stance].max()), swing_foot_tilt_max_deg=float(tilt[~stance].max()) if (~stance).any() else 0.0,
                   zmp_tracking_max=float(np.abs(motion.zmp - motion.zmp_ref).max()),
                   com_multibody_vs_lipm_max=float(np.abs(com_mb[:, :2] - motion.com).max()),
                   com_height_range=[float(com_mb[:, 2].min()), float(com_mb[:, 2].max())])
    print(name, summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--terrain", default="AB")
    a = ap.parse_args()
    os.makedirs(MEDIA, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    out = {n: render(n, a.fast) for n in a.terrain}
    path = os.path.join(RES, "walking.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(out)
    json.dump(old, open(path, "w"), indent=1)
