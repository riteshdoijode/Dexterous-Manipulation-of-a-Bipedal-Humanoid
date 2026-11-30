"""Episode runner: G1 + Dex3 grasp + whole-body QP in closed loop.

Control loop per physics step (500 Hz):
    mj_step1  -> positions/velocities current
    mj_subtreeVel
    finger torques (grasp controller, left hand PD)
    WBC QP     -> body torques
    external pushes (xfrc_applied)
    mj_step2
    measure hand-object contact wrench (consistent with this step's contacts) for the next QP

The first ``settle_s`` seconds (grasp initialisation with the palm-object weld for
``weld_s``) are excluded from all metrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from src.balance.init_state import foot_reference, stance_ik
from src.control.wbc import WBCRefs, WholeBodyController, external_contact_wrench
from src.manip.hand import HandRef, make_grasp, place_object_at_grasp, set_weld_to_current, trajectory_from_cfg
from src.model.build import Built, build_model, reset_to_stand


def _bent_init(b: Built, cfg: dict) -> np.ndarray:
    d = mujoco.MjData(b.model)
    reset_to_stand(b, d)
    q0 = d.qpos.copy()
    leg = cfg["task"]["stance"]["init_leg"]
    for base in (7, 13):
        q0[base + 0] = leg["hip_pitch"]
        q0[base + 3] = leg["knee"]
        q0[base + 4] = leg["ankle_pitch"]
    return q0


@dataclass
class StepLog:
    t: list = field(default_factory=list)
    com: list = field(default_factory=list)
    comv: list = field(default_factory=list)
    com_total: list = field(default_factory=list)
    pelvis_z: list = field(default_factory=list)
    tilt_deg: list = field(default_factory=list)
    foot_pos: list = field(default_factory=list)       # (2,3)
    foot_tilt_deg: list = field(default_factory=list)  # (2,)
    obj_rel: list = field(default_factory=list)
    obj_z: list = field(default_factory=list)
    qp_ok: list = field(default_factory=list)
    tau_ratio: list = field(default_factory=list)      # max |tau_cmd|/tau_max over body actuators
    tau_cmd: list = field(default_factory=list)
    qvel_act: list = field(default_factory=list)
    body_limit_active: list = field(default_factory=list)
    finger_over_range: list = field(default_factory=list)
    nonfoot_floor: list = field(default_factory=list)
    self_contacts: list = field(default_factory=list)
    solve_ms: list = field(default_factory=list)

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


class Episode:
    def __init__(self, cfg: dict, object_mass: float | None = None, with_object: bool = True):
        self.cfg = cfg
        self.b = build_model(cfg, object_mass=object_mass)
        self.m = self.b.model
        self.d = mujoco.MjData(self.m)
        self.i = self.b.idx
        self.with_object = with_object
        self.side = cfg["task"]["hand"]["side"]
        self.wbc = WholeBodyController(self.b, cfg["wbc"])
        self.grasp = make_grasp(self.b, cfg, self.side)
        self.traj = trajectory_from_cfg(cfg)
        self.fr = foot_reference(self.b)
        q0 = _bent_init(self.b, cfg)
        r0 = self.traj.ref(0.0)
        self.q_nom, self.ik_info = stance_ik(
            self.b, self.fr.support_center, cfg["task"]["stance"]["pelvis_height"],
            hand_targets={self.side: (r0.pos, r0.rot)}, q_init=q0, posture_q=q0, foot_ref=self.fr)
        self.posture = self.q_nom[self.wbc.act_qadr].copy()
        # finger bookkeeping (WBC order = sorted finger actuators)
        self.left_fing = np.array(self.i.finger_act["left"], dtype=int)
        self.left_qadr = self.wbc.act_qadr[self.left_fing] if len(self.left_fing) else np.zeros(0, int)
        self.left_dof = self.i.act_dof[self.left_fing] if len(self.left_fing) else np.zeros(0, int)
        self.left_target = self.q_nom[self.left_qadr] if len(self.left_fing) else np.zeros(0)
        self.obj_mass = float(self.m.body_mass[self.i.object_body])
        self.robot_mass = self.wbc.mass
        # nominal references from the IK pose
        dd = mujoco.MjData(self.m)
        dd.qpos[:] = self.q_nom
        mujoco.mj_forward(self.m, dd)
        self.com_z = float(dd.subtree_com[self.i.pelvis][2])
        self.pelvis_R = dd.xmat[self.i.pelvis].reshape(3, 3).copy()
        self.torso_R = dd.xmat[self.i.torso].reshape(3, 3).copy()
        self.c_des_xy = self.fr.support_center.copy()
        self.tau_ext = np.zeros(self.i.nv_robot)
        self.f_ext = np.zeros(3)
        self.t = 0.0
        self.log = StepLog()
        self.push = None  # (t0, duration, force(3), body)

    # ------------------------------------------------------------------ state
    def reset(self, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> None:
        m, d, i = self.m, self.d, self.i
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.q_nom if qpos is None else qpos
        d.qvel[:] = 0.0 if qvel is None else qvel
        mujoco.mj_forward(m, d)
        if self.with_object:
            place_object_at_grasp(self.b, d, self.side)
            set_weld_to_current(self.b, d, active=True)
        else:
            d.eq_active[i.grasp_weld] = 0
        self.t = 0.0
        self.tau_ext[:] = 0.0
        self.f_ext[:] = 0.0
        self.log = StepLog()
        self.wbc._init = False
        self.wbc.last_x = None
        self.foot0 = {s: (d.site_xpos[i.foot_site[s]].copy(), d.site_xmat[i.foot_site[s]].reshape(3, 3).copy())
                      for s in ("left", "right")}

    # ------------------------------------------------------------------ refs
    def com_target(self) -> np.ndarray:
        """Robot-CoM target that puts the robot+object CoM over the support centre."""
        c = np.array([self.c_des_xy[0], self.c_des_xy[1], self.com_z])
        if self.with_object and self.d.eq_active[self.i.grasp_weld] == 0:
            p = self.d.xpos[self.i.object_body]
            c[:2] = self.c_des_xy + (self.obj_mass / self.robot_mass) * (self.c_des_xy - p[:2])
        return c

    def refs(self, hand: HandRef | None) -> WBCRefs:
        return WBCRefs(com=self.com_target(), pelvis_rot=self.pelvis_R, torso_rot=self.torso_R,
                       hand=hand if hand is not None else self.traj.ref(0.0), posture=self.posture)

    # ------------------------------------------------------------------ step
    def step(self, hand: HandRef | None = None) -> None:
        m, d, i, c = self.m, self.d, self.i, self.cfg
        weld_s = c["task"]["hand"]["weld_s"]
        mujoco.mj_step1(m, d)
        mujoco.mj_subtreeVel(m, d)
        # finger torques in WBC order
        tau_f = np.zeros(m.nu)
        tau_f[self.grasp.act] = self.grasp.torques(d, self.t)
        if len(self.left_fing):
            tau_f[self.left_fing] = np.clip(
                1.0 * (self.left_target - d.qpos[self.left_qadr]) - 0.02 * d.qvel[self.left_dof],
                -self.i.tau_max[self.left_fing], self.i.tau_max[self.left_fing])
        out = self.wbc.compute(d, self.refs(hand), tau_f[self.wbc.fing_act], self.tau_ext, self.f_ext)
        d.ctrl[:] = out.ctrl
        d.xfrc_applied[:] = 0.0
        if self.push is not None:
            t0, dur, F, body = self.push
            if t0 <= self.t < t0 + dur:
                d.xfrc_applied[body, :3] = F
        if self.with_object and self.t >= weld_s:
            d.eq_active[i.grasp_weld] = 0
        self._record(out)
        mujoco.mj_step2(m, d)
        self.tau_ext, self.f_ext, counts = external_contact_wrench(self.b, d)
        self.log.nonfoot_floor.append(counts["nonfoot_floor"])
        self.log.self_contacts.append(counts["self"])
        self.t += m.opt.timestep

    def _record(self, out) -> None:
        d, i, L = self.d, self.i, self.log
        L.t.append(self.t)
        L.com.append(d.subtree_com[i.pelvis].copy())
        L.comv.append(d.subtree_linvel[i.pelvis].copy())
        if self.with_object:
            ct = (self.robot_mass * d.subtree_com[i.pelvis] + self.obj_mass * d.xpos[i.object_body]) / (self.robot_mass + self.obj_mass)
        else:
            ct = d.subtree_com[i.pelvis].copy()
        L.com_total.append(ct)
        L.pelvis_z.append(float(d.xpos[i.pelvis][2]))
        L.tilt_deg.append(float(np.degrees(np.arccos(np.clip(d.xmat[i.torso][8], -1, 1)))))
        fp, ft = [], []
        for s in ("left", "right"):
            fp.append(d.site_xpos[i.foot_site[s]].copy())
            R0 = self.foot0[s][1]
            R = d.site_xmat[i.foot_site[s]].reshape(3, 3)
            ft.append(float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))))
        L.foot_pos.append(fp)
        L.foot_tilt_deg.append(ft)
        P, O = i.palm_body[self.side], i.object_body
        Rp = d.xmat[P].reshape(3, 3)
        L.obj_rel.append(Rp.T @ (d.xpos[O] - d.xpos[P]))
        L.obj_z.append(float(d.xpos[O][2]))
        L.qp_ok.append(out.ok)
        ba = self.wbc.body_act
        L.tau_ratio.append(float(np.max(np.abs(out.tau_cmd[ba]) / self.i.tau_max[ba])))
        L.tau_cmd.append(out.tau_cmd.copy())
        L.qvel_act.append(d.qvel[self.i.act_dof].copy())
        q = d.qpos[self.wbc.body_qadr]
        rng = self.wbc.body_range
        L.body_limit_active.append(int(np.sum((q <= rng[:, 0] + 1e-4) | (q >= rng[:, 1] - 1e-4))))
        fa = np.concatenate([self.grasp.act, self.left_fing]).astype(int)
        fq = d.qpos[self.wbc.act_qadr[fa]]
        fr = np.array([self.m.jnt_range[self.m.actuator_trnid[a, 0]] for a in fa])
        L.finger_over_range.append(float(np.max(np.maximum(fr[:, 0] - fq, fq - fr[:, 1]))))
        L.solve_ms.append(out.solve_time_s * 1e3)

    def render_frame(self, renderer) -> np.ndarray:
        return renderer.render(self.d)
