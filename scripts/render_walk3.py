"""Stage 3: whole-body walking of the G1 over the stage 3 plans (heights, stairs, bar, turn,
slalom, random field), with checks and media.

Reads results/phase3.json, writes results/walk3_<name>.npz, results/walking3.json and
media/stage3_<name>.mp4/.gif/.png.
    MUJOCO_GL=egl python scripts/render_walk3.py [--only stairs,turn] [--fast]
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fsplan.humanoid import FOOT_Z, G1_SOLE, G1Kinematics, joint_trajectory_3d, scene_xml  # noqa: E402
from fsplan.planner3d import FootstepPlan3D  # noqa: E402
from fsplan.walking3d import walking_motion_3d  # noqa: E402
from run_phase3 import CASES  # noqa: E402

MEDIA = os.path.join(ROOT, "media")
RES = os.path.join(ROOT, "results")
LEFT_RGBA = np.array([0.85, 0.25, 0.20, 0.9])
RIGHT_RGBA = np.array([0.15, 0.40, 0.85, 0.9])


def plan_from_json(e):
    return FootstepPlan3D(np.array(e["left"]), np.array(e["right"]), np.array(e["yaw_left"]),
                          np.array(e["yaw_right"]), np.array(e["stone_left"]), np.array(e["stone_right"]),
                          e["first_left"], e["cost"], e["solve_time_s"], e["n_binaries"], e["n_steps"])


def pads(scn, plan):
    xb, xf, hw = G1_SOLE
    seen = set()
    for arr, yaw, rgba in ((plan.left, plan.yaw_left, LEFT_RGBA), (plan.right, plan.yaw_right, RIGHT_RGBA)):
        for p, th in zip(arr, yaw):
            key = (round(p[0], 3), round(p[1], 3), round(th, 3), tuple(rgba))
            if key in seen or scn.ngeom >= scn.maxgeom:
                continue
            seen.add(key)
            c, s = np.cos(th), np.sin(th)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            ctr = np.array([p[0], p[1], p[2] + 0.003]) + R @ np.array([(xf - xb) / 2, 0, 0])
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array([(xb + xf) / 2, hw, 0.003]), ctr,
                                R.ravel(), rgba.astype(np.float32))
            scn.ngeom += 1


def checks(kin, motion, qs):
    m, d = kin.model, kin.data
    com_mb, err_st, err_sw, tilt_st, tilt_ho = [], [], [], [], []
    for k, q in enumerate(qs):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        com_mb.append(d.subtree_com[kin.pelvis].copy())
        for j, (f, tg, yaw, stance) in enumerate((("left", motion.foot_L[k], motion.yaw_L[k], motion.support[k] != "R"),
                                                  ("right", motion.foot_R[k], motion.yaw_R[k], motion.support[k] != "L"))):
            i = kin.site[f]
            e = np.linalg.norm(tg - d.site_xpos[i])
            if stance and motion.heel_off[k, j]:
                # heel-off: the toe is the contact, so its position is the error
                c, s = np.cos(yaw), np.sin(yaw)
                Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                Rs = d.site_xmat[i].reshape(3, 3)
                e = np.linalg.norm(tg + Rz @ kin.site_R0[f] @ kin.toe_local[f] - (d.site_xpos[i] + Rs @ kin.toe_local[f]))
            if stance:
                err_st.append(e)
                c, s = np.cos(yaw), np.sin(yaw)
                Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                Rr = (Rz @ kin.site_R0[f]).T @ d.site_xmat[i].reshape(3, 3)
                ang = np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
                (tilt_ho if motion.heel_off[k, j] else tilt_st).append(ang)
            else:
                err_sw.append(e)
    return np.array(com_mb), np.array(err_st), np.array(err_sw or [0.0]), np.array(tilt_st), np.array(tilt_ho or [0.0])


def render(name, e, fast=False, size=(1280, 720)):
    ter = CASES[name][0]()
    plan = plan_from_json(e)
    motion = walking_motion_3d(plan, ter, G1_SOLE, foot_z=FOOT_Z)
    kin = G1Kinematics(scene_xml(ter))
    qs, ik_err = joint_trajectory_3d(kin, motion)
    com_mb, err_st, err_sw, tilt_st, tilt_ho = checks(kin, motion, qs)
    np.savez_compressed(os.path.join(RES, f"walk3_{name}.npz"), t=motion.t, com=motion.com, zmp_ref=motion.zmp_ref,
                        zmp=motion.zmp, zmp_3d=motion.zmp_3d, foot_L=motion.foot_L, foot_R=motion.foot_R,
                        yaw_L=motion.yaw_L, yaw_R=motion.yaw_R, ground=motion.ground, com_base=motion.com_base,
                        support=motion.support, clearance=motion.clearance, qpos=qs, ik_err=ik_err,
                        com_multibody=com_mb)
    m, d = kin.model, kin.data
    m.vis.map.zfar = 200
    W, H = size
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()
    stride = 3
    frames = []
    lookat = None
    for k in range(0, len(qs), stride * (5 if fast else 1)):
        d.qpos[:] = qs[k]
        mujoco.mj_forward(m, d)
        tgt = np.array([d.qpos[0], d.qpos[1], d.qpos[2] - 0.3])
        lookat = tgt if lookat is None else 0.92 * lookat + 0.08 * tgt
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = 2.6, 215 + np.degrees(motion.pelvis_yaw[k]) * 0.6, -18
        r.update_scene(d, cam, opt)
        pads(r.scene, plan)
        frames.append(r.render())
    imageio.mimwrite(os.path.join(MEDIA, f"stage3_{name}.mp4"), frames, fps=1 / (stride * 0.01), quality=8,
                     macro_block_size=8)
    gif = [Image.fromarray(f).resize((560, 315), Image.LANCZOS) for f in frames[::3]]
    gif[0].save(os.path.join(MEDIA, f"stage3_{name}.gif"), save_all=True, append_images=gif[1:],
                duration=int(1000 * 3 * stride * 0.01), loop=0, optimize=False)
    # still: oblique view of the whole course at two instants
    lo, hi = ter.bounds()
    stills = []
    for k in (int(0.4 * len(qs)), int(0.75 * len(qs))):
        d.qpos[:] = qs[k]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.25]
        cam.distance, cam.azimuth, cam.elevation = 3.6, 235, -28
        r.update_scene(d, cam, opt)
        pads(r.scene, plan)
        stills.append(r.render())
    imageio.imwrite(os.path.join(MEDIA, f"stage3_{name}.png"), np.concatenate(stills, axis=1))
    clr = motion.clearance[np.isfinite(motion.clearance)]
    return dict(duration_s=float(motion.t[-1]), n_moves=len(motion.steps),
                foot_err_stance_max=float(err_st.max()), foot_err_swing_max=float(err_sw.max()),
                stance_tilt_max_deg=float(tilt_st.max()), heel_off_tilt_max_deg=float(tilt_ho.max()),
                swing_clearance_min=float(clr.min()) if len(clr) else None,
                swing_lift_max=float(max(s[5] for s in motion.steps)),
                zmp_tracking_max=float(np.abs(motion.zmp - motion.zmp_ref).max()),
                zmp3d_vs_ref_max=float(np.abs(motion.zmp_3d - motion.zmp_ref).max()),
                com_multibody_vs_lipm_max=float(np.abs(com_mb[:, :2] - motion.com[:, :2]).max()),
                com_height_range=[float(motion.com[:, 2].min()), float(motion.com[:, 2].max())],
                ik_residual_median=float(np.median(ik_err)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--plans", default=os.path.join(RES, "phase3.json"))
    a = ap.parse_args()
    P = json.load(open(a.plans))["plans"]
    path = os.path.join(RES, "walking3.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for name in (a.only.split(",") if a.only else P):
        out[name] = render(name, P[name], fast=a.fast)
        print(name, out[name], flush=True)
        json.dump(out, open(path, "w"), indent=1)
