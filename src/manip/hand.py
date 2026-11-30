"""Hand-side manipulation: grasp control, grasp initialisation, reorientation trajectory.

Grasp initialisation: the object is placed at the grasp site, aligned with the palm. A soft
palm-object weld holds it while the fingers close (``weld_s`` seconds); then the weld is
switched off. That phase is excluded from all metrics.

Reorientation (in-grasp, via hand trajectory): the grasp site follows a min-jerk path from
the near-body hold pose to an extended presentation pose, while rotating by ``theta`` about
a fixed world axis (the forward/sagittal axis, see configs/task.yaml). The path is phase
parameterised, p in [0, 1], with p_dot = s / T_nom and s in [s_min, 1].
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from src.model.build import Built


# ----------------------------------------------------------------------------- object/weld
def place_object_at_grasp(b: Built, data: mujoco.MjData, side: str = "right") -> None:
    """Put the object at the grasp site with the palm's orientation (zero velocity)."""
    i = b.idx
    mujoco.mj_kinematics(b.model, data)
    gs = i.grasp_site[side]
    data.qpos[i.obj_qadr: i.obj_qadr + 3] = data.site_xpos[gs]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, data.site_xmat[gs])
    data.qpos[i.obj_qadr + 3: i.obj_qadr + 7] = q
    data.qvel[i.obj_dadr: i.obj_dadr + 6] = 0.0
    mujoco.mj_forward(b.model, data)


def set_weld_to_current(b: Built, data: mujoco.MjData, active: bool = True) -> None:
    """Set the palm->object weld relative pose to the current one and (de)activate it.

    Convention verified in NOTES.md: relpos = R1^T (p2 - p1), relquat = q1^-1 * q2,
    with body1 = palm and body2 = object.
    """
    m, i = b.model, b.idx
    e = i.grasp_weld
    p1 = data.xpos[m.eq_obj1id[e]]
    p2 = data.xpos[m.eq_obj2id[e]]
    R1 = data.xmat[m.eq_obj1id[e]].reshape(3, 3)
    q1inv = np.zeros(4)
    mujoco.mju_negQuat(q1inv, data.xquat[m.eq_obj1id[e]])
    rq = np.zeros(4)
    mujoco.mju_mulQuat(rq, q1inv, data.xquat[m.eq_obj2id[e]])
    m.eq_data[e, 0:3] = 0.0
    m.eq_data[e, 3:6] = R1.T @ (p2 - p1)
    m.eq_data[e, 6:10] = rq
    m.eq_data[e, 10] = 1.0
    data.eq_active[e] = 1 if active else 0


def object_relative_pose(b: Built, data: mujoco.MjData, side: str = "right") -> tuple[np.ndarray, np.ndarray]:
    """Object position (palm frame) and rotation vector (palm frame) relative to the palm body."""
    i = b.idx
    P, O = i.palm_body[side], i.object_body
    R = data.xmat[P].reshape(3, 3)
    pos = R.T @ (data.xpos[O] - data.xpos[P])
    qinv = np.zeros(4)
    mujoco.mju_negQuat(qinv, data.xquat[P])
    rq = np.zeros(4)
    mujoco.mju_mulQuat(rq, qinv, data.xquat[O])
    rv = np.zeros(3)
    mujoco.mju_quat2Vel(rv, rq, 1.0)
    return pos, rv


# ----------------------------------------------------------------------------- grasp control
class Dex3Grasp:
    """Force-controlled Dex3-1 grasp: stiff thumb base, constant squeeze torques.

    Finger order (actuators): thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1.
    The torques are computed here and applied directly; the WBC treats finger joints as
    quasi-static (see src/control/wbc.py).
    """

    def __init__(self, b: Built, hcfg: dict, side: str = "right"):
        self.b = b
        self.cfg = hcfg
        m = b.model
        self.act = np.array(b.idx.finger_act[side])
        self.dof = b.idx.act_dof[self.act]
        self.qadr = np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in self.act])
        self.tau_max = b.idx.tau_max[self.act]

    def torques(self, data: mujoco.MjData, t_close: float) -> np.ndarray:
        c = self.cfg
        q = data.qpos[self.qadr]
        v = data.qvel[self.dof]
        ramp = float(np.clip(t_close / c["ramp_s"], 0.0, 1.0)) * c.get("squeeze_scale", 1.0)
        kd = c["kd"]
        tau = np.array([
            c["kp_thumb0"] * (c["thumb0_target"] - q[0]),
            c["kp_thumb1"] * (c["thumb1_target"] - q[1]),
            ramp * c["squeeze_thumb2"],
            ramp * c["squeeze_base"],
            c["kp_distal"] * (c["distal_target"] - q[4]),
            ramp * c["squeeze_base"],
            c["kp_distal"] * (c["distal_target"] - q[6]),
        ]) - kd * v
        return np.clip(tau, -self.tau_max, self.tau_max)


class AllegroGrasp:
    """Force-controlled Allegro power grasp.

    Actuator order: ff j0..j3, mf j0..j3, rf j0..j3, th j0..j3.
    - finger spread joints (j0): PD to ``spread_target``;
    - finger flexion joints (j1..j3): constant closing torques ``squeeze_flex`` (ramped);
    - thumb j0 (opposition) and j1 (rotation): stiff PD to their targets;
    - thumb j2, j3 (flexion): constant closing torque ``squeeze_thumb`` (ramped).
    All torques are clipped to the actuator limits (0.7 Nm, configs/model.yaml).
    """

    def __init__(self, b: Built, hcfg: dict, side: str = "right"):
        self.b = b
        self.cfg = hcfg
        m = b.model
        self.act = np.array(b.idx.finger_act[side])
        if len(self.act) != 16:
            raise ValueError("AllegroGrasp needs the 16 Allegro actuators")
        self.dof = b.idx.act_dof[self.act]
        self.qadr = np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in self.act])
        self.tau_max = b.idx.tau_max[self.act]

    def torques(self, data: mujoco.MjData, t_close: float) -> np.ndarray:
        c = self.cfg
        q = data.qpos[self.qadr]
        v = data.qvel[self.dof]
        ramp = float(np.clip(t_close / c["ramp_s"], 0.0, 1.0)) * c.get("squeeze_scale", 1.0)
        tau = np.zeros(16)
        sq = np.asarray(c["squeeze_flex"], float)       # per-joint j1..j3 closing torque
        for f in range(3):
            k = 4 * f
            tau[k] = c["kp_spread"] * (c["spread_target"][f] - q[k])
            tau[k + 1: k + 4] = ramp * sq
        tau[12] = c["kp_thumb"] * (c["thumb0_target"] - q[12])
        tau[13] = c["kp_thumb"] * (c["thumb1_target"] - q[13])
        tau[14: 16] = ramp * np.asarray(c["squeeze_thumb"], float)
        tau -= c["kd"] * v
        return np.clip(tau, -self.tau_max, self.tau_max)


def make_grasp(b: Built, cfg: dict, side: str = "right"):
    hand = cfg["model"]["robot"]["hand"]
    if hand == "dex3":
        return Dex3Grasp(b, cfg["task"]["hand"]["dex3"], side)
    if hand == "allegro":
        return AllegroGrasp(b, cfg["task"]["hand"]["allegro"], side)
    raise ValueError(f"unknown hand type {hand}")


# ----------------------------------------------------------------------------- trajectory
def min_jerk(u: float) -> tuple[float, float, float]:
    """Min-jerk time scaling: value, d/du, d2/du2 for u in [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    ds = 30 * u**2 - 60 * u**3 + 30 * u**4
    dds = 60 * u - 180 * u**2 + 120 * u**3
    return s, ds, dds


@dataclass
class HandRef:
    pos: np.ndarray
    rot: np.ndarray       # 3x3
    vel: np.ndarray       # linear velocity
    angvel: np.ndarray    # world-frame angular velocity
    acc: np.ndarray
    angacc: np.ndarray


class ReorientTrajectory:
    """Grasp-site pose path: hold -> present, rotating theta about a fixed world axis."""

    def __init__(self, p_hold, R_hold, p_present, axis, theta_rad):
        self.p0 = np.asarray(p_hold, float)
        self.p1 = np.asarray(p_present, float)
        self.R0 = np.asarray(R_hold, float)
        self.axis = np.asarray(axis, float) / np.linalg.norm(axis)
        self.theta = float(theta_rad)

    def rot_at(self, sigma: float) -> np.ndarray:
        return Rot.from_rotvec(self.axis * self.theta * sigma).as_matrix() @ self.R0

    def ref(self, p: float, pdot: float = 0.0, pddot: float = 0.0) -> HandRef:
        """Reference at phase p with phase rate pdot [1/s] and phase acceleration pddot [1/s^2]."""
        sg, dsg, ddsg = min_jerk(p)
        dp = self.p1 - self.p0
        pos = self.p0 + sg * dp
        vel = dsg * pdot * dp
        acc = (ddsg * pdot**2 + dsg * pddot) * dp
        w = self.axis * self.theta
        return HandRef(
            pos=pos,
            rot=self.rot_at(sg),
            vel=vel,
            angvel=w * dsg * pdot,
            acc=acc,
            angacc=w * (ddsg * pdot**2 + dsg * pddot),
        )


def trajectory_from_cfg(cfg: dict) -> ReorientTrajectory:
    t = cfg["task"]["reorient"]
    R_hold = Rot.from_euler("xyz", t["hold_rpy_deg"], degrees=True).as_matrix()
    return ReorientTrajectory(t["hold_pos"], R_hold, t["present_pos"], t["axis"], np.radians(t["theta_deg"]))
