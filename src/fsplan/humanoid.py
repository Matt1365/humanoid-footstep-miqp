"""Whole-body kinematics of the Unitree G1 humanoid for a walking motion.

For every sample the joint angles of the floating base and both legs solve, by
damped least squares, the stacked task
    centre of mass (x, y)  = planned LIPM centre of mass
    pelvis height          = constant
    pelvis orientation     = upright, facing +x
    left / right sole site = planned foot position, sole flat
which is 18 equations for 6 + 12 unknowns.  The arms swing opposite to the legs.
The result is a kinematic animation (no contact forces are simulated); its
dynamic feasibility is argued through the ZMP of the planned centre of mass.
"""
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G1_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "third_party", "unitree_g1"))
LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
G1_SOLE = (0.06, 0.13, 0.035)  # sole extent behind, ahead of and beside the foot site [m], with 5 mm margin
FOOT_Z = 0.033          # sole site height above the ground in the stand keyframe [m]


def scene_xml(terrain, stone_depth=0.30, water_depth=0.32, colors=None):
    """MJCF of the G1 standing on the terrain's stepping stones above dark water."""
    colors = colors or {}
    lo, hi = terrain.bounds()
    cx, cy = (lo + hi) / 2
    sx, sy = (hi - lo) / 2 + 1.5
    geoms = []
    for s in terrain.stones:
        kind = s.name.split("_")[0]
        rgba = colors.get(kind, {"initial": "0.35 0.62 0.45 1", "goal": "0.30 0.48 0.78 1",
                                 "lateral": "0.62 0.58 0.52 1"}.get(kind, "0.70 0.66 0.58 1"))
        hz = (stone_depth + s.z) / 2
        geoms.append(f'<geom name="{s.name}" type="box" pos="{s.center[0]:.4f} {s.center[1]:.4f} '
                     f'{s.z - hz + s.z * 0:.4f}" size="{s.width / 2 - 0.004:.4f} {s.height / 2 - 0.004:.4f} {hz:.4f}" '
                     f'rgba="{rgba}" material="stone"/>')
    for j, (c, size, ztop) in enumerate(getattr(terrain, "obstacles", [])):
        hz = (stone_depth + ztop) / 2
        geoms.append(f'<geom name="obstacle_{j}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {ztop - hz:.4f}" '
                     f'size="{size[0] / 2:.4f} {size[1] / 2:.4f} {hz:.4f}" rgba="0.62 0.30 0.22 1" material="stone"/>')
    return f"""<mujoco model="g1_stepping_stones">
  <include file="g1.xml"/>
  <statistic center="{cx:.3f} {cy:.3f} 0.6" extent="2.5"/>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.25 0.25 0.28" specular="0 0 0"/>
    <rgba haze="0.82 0.86 0.92 1"/>
    <global azimuth="140" elevation="-18" offwidth="1920" offheight="1080"/>
    <quality shadowsize="8192"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.86 0.90 0.96" rgb2="0.55 0.66 0.80" width="512" height="3072"/>
    <texture name="water" type="2d" builtin="checker" rgb1="0.11 0.24 0.36" rgb2="0.115 0.25 0.37" width="512" height="512"/>
    <material name="water" texture="water" texrepeat="8 8" reflectance="0.35"/>
    <texture name="stone" type="2d" builtin="flat" mark="random" random="0.08" rgb1="1 1 1" markrgb="0.75 0.75 0.75" width="256" height="256"/>
    <material name="stone" texture="stone" texrepeat="3 3" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="{cx:.3f} {cy - 2:.3f} 5" dir="0 0.35 -1" directional="true" castshadow="true" diffuse="0.75 0.75 0.72"/>
    <geom name="water" type="plane" pos="{cx:.3f} {cy:.3f} {-water_depth:.3f}" size="{sx:.3f} {sy:.3f} 0.1" material="water" contype="0" conaffinity="0"/>
    {chr(10).join('    ' + g for g in geoms)}
  </worldbody>
</mujoco>"""


class G1Kinematics:
    def __init__(self, xml):
        path = os.path.join(G1_DIR, "_scene_generated.xml")
        with open(path, "w") as f:
            f.write(xml)
        self.model = mujoco.MjModel.from_xml_path(path)
        self.data = mujoco.MjData(self.model)
        m = self.model
        mujoco.mj_resetDataKeyframe(m, self.data, 0)
        mujoco.mj_forward(m, self.data)
        self.q_stand = self.data.qpos.copy()
        self.dofs = list(range(6)) + [m.jnt_dofadr[m.joint(n).id] for n in LEG_JOINTS]
        self.qadr = [m.jnt_qposadr[m.joint(n).id] for n in LEG_JOINTS]
        self.lims = np.array([m.jnt_range[m.joint(n).id] for n in LEG_JOINTS])
        self.site = {f: m.site(f"{f}_foot").id for f in ("left", "right")}
        self.site_R0 = {f: self.data.site_xmat[i].reshape(3, 3).copy() for f, i in self.site.items()}
        # toe point: front edge of the sole on the ground, stored in the site frame
        self.toe_local = {f: self.site_R0[f].T @ np.array([0.12, 0.0, -FOOT_Z]) for f in self.site}
        self.pelvis = m.body("pelvis").id
        self.arm = {n: m.jnt_qposadr[m.joint(n).id] for n in
                    ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
                     "left_elbow_joint", "right_elbow_joint",
                     "left_shoulder_roll_joint", "right_shoulder_roll_joint")}

    def com(self):
        return self.data.subtree_com[self.pelvis].copy()

    def solve(self, com_xy, pelvis_z, foot_l, foot_r, q_init=None, iters=30, damping=1e-4, w_rot=(1.0, 1.0),
              pelvis_R=None, feet_R=(None, None), toe=(False, False), w_pz=1.0):
        """Damped least squares IK. w_rot weights the orientation task of each foot (left, right);
        a foot in the air gets a small weight so that it may roll where the ankle limit requires.
        The returned residual is the weighted task error."""
        m, d = self.model, self.data
        if q_init is not None:
            d.qpos[:] = q_init
        nv = m.nv
        for _ in range(iters):
            mujoco.mj_forward(m, d)
            rows, errs = [], []
            # centre of mass x, y
            Jc = np.zeros((3, nv)); mujoco.mj_jacSubtreeCom(m, d, Jc, self.pelvis)
            rows.append(Jc[:2]); errs.append(com_xy - d.subtree_com[self.pelvis][:2])
            # pelvis height and orientation
            Jp = np.zeros((3, nv)); Jr = np.zeros((3, nv))
            mujoco.mj_jacBody(m, d, Jp, Jr, self.pelvis)
            rows.append(w_pz * Jp[2:3]); errs.append([w_pz * (pelvis_z - d.xpos[self.pelvis][2])])
            R = d.xmat[self.pelvis].reshape(3, 3)
            rows.append(Jr); errs.append(_rot_err(np.eye(3) if pelvis_R is None else pelvis_R, R))
            # feet
            for f, target, w, Rf, tw in (("left", foot_l, w_rot[0], feet_R[0], toe[0]),
                                         ("right", foot_r, w_rot[1], feet_R[1], toe[1])):
                i = self.site[f]
                Jp = np.zeros((3, nv)); Jr = np.zeros((3, nv))
                mujoco.mj_jacSite(m, d, Jp, Jr, i)
                if tw:
                    # heel-off: the toe stays where the flat foot had it, the heel may rise
                    Rs = d.site_xmat[i].reshape(3, 3)
                    pt = d.site_xpos[i] + Rs @ self.toe_local[f]
                    Rd = (Rf if Rf is not None else np.eye(3)) @ self.site_R0[f]
                    tgt = target + Rd @ self.toe_local[f]
                    Jt = np.zeros((3, nv))
                    mujoco.mj_jac(m, d, Jt, None, pt, m.site_bodyid[i])
                    rows.append(Jt); errs.append(tgt - pt)
                else:
                    rows.append(Jp); errs.append(target - d.site_xpos[i])
                rows.append(w * Jr); errs.append(w * _rot_err(self.site_R0[f] if Rf is None else Rf @ self.site_R0[f],
                                                                d.site_xmat[i].reshape(3, 3)))
            J = np.vstack(rows)[:, self.dofs]
            e = np.concatenate([np.atleast_1d(x) for x in errs])
            # Levenberg-Marquardt style damping: grows with the error, so an unreachable target
            # gives a small, bounded step instead of a jump away from the current posture
            lam = damping + 0.05 * float(e @ e)
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(len(e)), e)
            big = np.max(np.abs(dq))
            if big > 0.15:                      # limit the step: keeps the iteration in the region of the linearisation
                dq *= 0.15 / big
            v = np.zeros(nv); v[self.dofs] = dq
            mujoco.mj_integratePos(m, d.qpos, v, 1.0)
            q = d.qpos[self.qadr]
            d.qpos[self.qadr] = np.clip(q, self.lims[:, 0], self.lims[:, 1])
            if np.linalg.norm(e) < 1e-5:
                break
        mujoco.mj_forward(m, d)
        return d.qpos.copy(), float(np.linalg.norm(e))

    def set_arms(self, swing):
        """Arm swing opposite to the legs; swing in [-1, 1] follows the left foot."""
        d = self.data
        d.qpos[self.arm["left_shoulder_pitch_joint"]] = 0.2 - 0.35 * swing
        d.qpos[self.arm["right_shoulder_pitch_joint"]] = 0.2 + 0.35 * swing
        d.qpos[self.arm["left_elbow_joint"]] = 1.1
        d.qpos[self.arm["right_elbow_joint"]] = 1.1
        d.qpos[self.arm["left_shoulder_roll_joint"]] = 0.2
        d.qpos[self.arm["right_shoulder_roll_joint"]] = -0.2


def _rot_err(R_des, R):
    """Small-angle orientation error (world frame) taking R to R_des."""
    E = R_des @ R.T
    return 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])


def joint_trajectory(kin, motion, pelvis_z=0.72, w_swing=0.05):
    """Joint configurations for every sample of a walking motion.

    Tasks: CoM x, y from the LIPM, pelvis height and upright orientation, both
    foot positions, and flat feet. The orientation of a foot in the air is weighted
    by w_swing: with a wide stance the swing leg leans outwards further than the
    G1 ankle roll range (+-15 deg) allows with a flat sole, so the swinging foot
    is allowed to roll and lands flat again. Returns joint positions, the residual
    of each sample and the pelvis height profile.
    """
    qs, errs = [], []
    q = kin.q_stand.copy()
    q[2] = pelvis_z
    for k in range(len(motion.t)):
        # arm swing from the forward offset between the feet
        swing = np.clip((motion.foot_L[k, 0] - motion.foot_R[k, 0]) / 0.3, -1, 1)
        w = tuple(1.0 if f[k, 2] < FOOT_Z + 2e-3 else w_swing for f in (motion.foot_L, motion.foot_R))
        kin.data.qpos[:] = q
        kin.set_arms(swing)
        q, err = kin.solve(motion.com[k], pelvis_z, motion.foot_L[k], motion.foot_R[k],
                           q_init=kin.data.qpos.copy(), iters=40 if k == 0 else 12, w_rot=w)
        qs.append(q); errs.append(err)
    return np.array(qs), np.array(errs), np.full(len(motion.t), pelvis_z)


def _Rz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def joint_trajectory_3d(kin, motion, pelvis_above_com=0.06, w_swing=0.05):
    """Joint configurations for a stage 3 motion: pelvis height and yaw follow the terrain
    and the feet, feet turn with their planned yaw."""
    qs, errs = [], []
    q = kin.q_stand.copy()
    q[:2] = 0.5 * (motion.foot_L[0, :2] + motion.foot_R[0, :2])
    q[2] = motion.com[0, 2] + pelvis_above_com
    q[3:7] = [np.cos(motion.pelvis_yaw[0] / 2), 0, 0, np.sin(motion.pelvis_yaw[0] / 2)]
    # first a stand with the CoM above the foot points, then move it to the start of the motion
    # in small steps: the legs are almost straight, so a large first step leaves the region
    # where the linearisation holds
    mid = 0.5 * (motion.foot_L[0, :2] + motion.foot_R[0, :2])
    for a in np.linspace(0, 1, 11):
        kin.data.qpos[:] = q
        q, _ = kin.solve(mid + a * (motion.com[0, :2] - mid), motion.com[0, 2] + pelvis_above_com,
                         motion.foot_L[0], motion.foot_R[0], q_init=kin.data.qpos.copy(), iters=60,
                         pelvis_R=_Rz(motion.pelvis_yaw[0]), feet_R=(_Rz(motion.yaw_L[0]), _Rz(motion.yaw_R[0])))
    for k in range(len(motion.t)):
        # arm swing from the forward offset between the feet, in the pelvis frame
        ps = motion.pelvis_yaw[k]
        fwd = np.array([np.cos(ps), np.sin(ps)])
        swing = np.clip(fwd @ (motion.foot_L[k, :2] - motion.foot_R[k, :2]) / 0.3, -1, 1)
        ground_L = motion.foot_L[k, 2] - FOOT_Z
        ground_R = motion.foot_R[k, 2] - FOOT_Z
        inair = (motion.support[k] == "R", motion.support[k] == "L")
        # a foot in the air, or a trailing foot in the double support before its swing (heel-off),
        # gets a small weight on its orientation; its position is still tracked
        ho = [motion.heel_off is not None and bool(motion.heel_off[k, j]) for j in range(2)]
        free = [inair[j] or ho[j] for j in range(2)]
        w = (w_swing if free[0] else 1.0, w_swing if free[1] else 1.0)
        kin.data.qpos[:] = q
        kin.set_arms(swing)
        q, err = kin.solve(motion.com[k, :2], motion.com[k, 2] + pelvis_above_com, motion.foot_L[k], motion.foot_R[k],
                           q_init=kin.data.qpos.copy(), iters=40 if k == 0 else 15, w_rot=w,
                           pelvis_R=_Rz(ps), feet_R=(_Rz(motion.yaw_L[k]), _Rz(motion.yaw_R[k])), toe=tuple(ho),
                           w_pz=0.1 if any(ho) else 1.0)
        qs.append(q); errs.append(err)
    return np.array(qs), np.array(errs)
