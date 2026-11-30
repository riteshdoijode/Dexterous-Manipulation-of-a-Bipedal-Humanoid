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
    hand_vel: list = field(default_factory=list)       # grasp-site linear velocity (world)

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


class Episode:
    def __init__(self, cfg: dict, object_mass: float | None = None, with_object: bool = True,
                 grasp_mode: str = "contact", hold_pos: np.ndarray | None = None, arm_mode: str = "hold"):
        """grasp_mode: 'contact' (fingers + friction; default) or 'weld' (palm weld kept on,
        sensitivity analysis only). hold_pos overrides the grasp-site hold position (arm extension)."""
        self.cfg = cfg
        self.grasp_mode = grasp_mode
        if arm_mode not in ("hold", "neutral"):
            raise ValueError(arm_mode)
        if arm_mode == "neutral" and with_object:
            raise ValueError("neutral arms (no hand task) only without an object")
        self.arm_mode = arm_mode
        self.b = build_model(cfg, object_mass=object_mass)
        self.m = self.b.model
        self.d = mujoco.MjData(self.m)
        self.i = self.b.idx
        self.with_object = with_object
        self.side = cfg["task"]["hand"]["side"]
        self.wbc = WholeBodyController(self.b, cfg["wbc"])
        self.grasp = make_grasp(self.b, cfg, self.side)
        self.traj = trajectory_from_cfg(cfg)
        if hold_pos is not None:
            self.traj.p0 = np.asarray(hold_pos, float)
        self.fr = foot_reference(self.b)
        self.obj_mass = float(self.m.body_mass[self.i.object_body])
        self.robot_mass = self.wbc.mass
        q0 = _bent_init(self.b, cfg)
        r0 = self.traj.ref(0.0)
        # Nominal pose and posture path use the same CoM target as the WBC: the robot CoM placed
        # so that the robot+object CoM is over the support centre (object at the grasp site).
        self.q_nom, self.ik_info = stance_ik(
            self.b, self._robot_com_target(r0.pos), cfg["task"]["stance"]["pelvis_height"],
            hand_targets={self.side: (r0.pos, r0.rot)} if arm_mode == "hold" else None,
            q_init=q0, posture_q=q0, foot_ref=self.fr)
        self.posture = self.q_nom[self.wbc.act_qadr].copy()
        # Posture reference along the task: IK configurations at phase waypoints (consistent with
        # the hand reference, so the posture task does not fight the hand task).
        self.path_p = np.linspace(0.0, 1.0, 11)
        self.path_q = None
        self.path_pel_p = self.path_pel_R = None
        if arm_mode == "hold":
            Q, PP, PR, qprev = [], [], [], self.q_nom
            dk = mujoco.MjData(self.m)
            for p_ in self.path_p:
                r_ = self.traj.ref(float(p_))
                qp_, _ = stance_ik(self.b, self._robot_com_target(r_.pos), cfg["task"]["stance"]["pelvis_height"],
                                   hand_targets={self.side: (r_.pos, r_.rot)}, q_init=qprev, posture_q=q0,
                                   foot_ref=self.fr, iters=200)
                Q.append(qp_[self.wbc.act_qadr])
                dk.qpos[:] = qp_
                mujoco.mj_kinematics(self.m, dk)
                PP.append(dk.xpos[self.i.pelvis].copy())
                PR.append(dk.xmat[self.i.pelvis].reshape(3, 3).copy())
                qprev = qp_
            self.path_q = np.array(Q)
            self.path_pel_p = np.array(PP)
            self.path_pel_R = np.array(PR)
        # finger bookkeeping (WBC order = sorted finger actuators)
        self.left_fing = np.array(self.i.finger_act["left"], dtype=int)
        self.left_qadr = self.wbc.act_qadr[self.left_fing] if len(self.left_fing) else np.zeros(0, int)
        self.left_dof = self.i.act_dof[self.left_fing] if len(self.left_fing) else np.zeros(0, int)
        self.left_target = self.q_nom[self.left_qadr] if len(self.left_fing) else np.zeros(0)
        # nominal references from the IK pose
        dd = mujoco.MjData(self.m)
        dd.qpos[:] = self.q_nom
        mujoco.mj_forward(self.m, dd)
        self.com_z = float(dd.subtree_com[self.i.pelvis][2])
        self.pelvis_R = dd.xmat[self.i.pelvis].reshape(3, 3).copy()
        self.pelvis_p = dd.xpos[self.i.pelvis].copy()
        self.torso_R = dd.xmat[self.i.torso].reshape(3, 3).copy()
        self.c_des_xy = self.fr.support_center.copy()
        self.snapshot = None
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
            self._park_object()
            d.eq_active[i.grasp_weld] = 0
        self.t = 0.0
        self.tau_ext[:] = 0.0
        self.f_ext[:] = 0.0
        self.log = StepLog()
        self.wbc.reset()
        self.foot0 = {s: (d.site_xpos[i.foot_site[s]].copy(), d.site_xmat[i.foot_site[s]].reshape(3, 3).copy())
                      for s in ("left", "right")}

    def _robot_com_target(self, obj_pos: np.ndarray) -> np.ndarray:
        c = self.fr.support_center.copy()
        if not self.with_object:
            return c
        return c + (self.obj_mass / self.robot_mass) * (c - np.asarray(obj_pos, float)[:2])

    def _park_object(self) -> None:
        d, i = self.d, self.i
        d.qpos[i.obj_qadr: i.obj_qadr + 7] = [5.0, 5.0, 0.2, 1, 0, 0, 0]
        d.qvel[i.obj_dadr: i.obj_dadr + 6] = 0.0
        mujoco.mj_forward(self.m, d)

    def settle_snapshot(self, settle_s: float = 1.0) -> dict:
        """Run the grasp initialisation at the nominal pose; record finger joints and the
        object pose relative to the palm (reused to initialise region/eval trials)."""
        self.reset()
        for _ in range(int(round(settle_s / self.m.opt.timestep))):
            self.step()
        d, i = self.d, self.i
        fa = np.concatenate([self.grasp.act, self.left_fing]).astype(int)
        P, O = i.palm_body[self.side], i.object_body
        Rp = d.xmat[P].reshape(3, 3)
        qpi = np.zeros(4)
        mujoco.mju_negQuat(qpi, d.xquat[P])
        qrel = np.zeros(4)
        mujoco.mju_mulQuat(qrel, qpi, d.xquat[O])
        self.snapshot = {
            "finger_qadr": self.wbc.act_qadr[fa].copy(),
            "finger_q": d.qpos[self.wbc.act_qadr[fa]].copy(),
            "obj_rel_pos": Rp.T @ (d.xpos[O] - d.xpos[P]),
            "obj_rel_quat": qrel,
            "dropped": bool(d.xpos[O][2] < 0.5),
        }
        return self.snapshot

    def reset_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Start a trial from (qpos, qvel) of the robot with the settled grasp (no weld)."""
        if self.snapshot is None:
            raise RuntimeError("call settle_snapshot() first")
        m, d, i, sn = self.m, self.d, self.i, self.snapshot
        mujoco.mj_resetData(m, d)
        d.qpos[: i.nq_robot] = qpos[: i.nq_robot]
        d.qvel[: i.nv_robot] = qvel[: i.nv_robot]
        d.qpos[sn["finger_qadr"]] = sn["finger_q"]
        mujoco.mj_forward(m, d)
        if self.with_object:
            P, O = i.palm_body[self.side], i.object_body
            Rp = d.xmat[P].reshape(3, 3)
            pos = d.xpos[P] + Rp @ sn["obj_rel_pos"]
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, d.xquat[P], sn["obj_rel_quat"])
            d.qpos[i.obj_qadr: i.obj_qadr + 3] = pos
            d.qpos[i.obj_qadr + 3: i.obj_qadr + 7] = q
            # rigid-attachment velocity: point Jacobian of the palm body at the object position
            jp = np.zeros((3, m.nv))
            jr = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, jr, pos, P)
            vlin = jp @ d.qvel
            w = jr @ d.qvel
            d.qvel[i.obj_dadr: i.obj_dadr + 3] = vlin
            # free-joint angular velocity is expressed in the body (local) frame
            Ro = np.zeros(9)
            mujoco.mju_quat2Mat(Ro, q)
            d.qvel[i.obj_dadr + 3: i.obj_dadr + 6] = Ro.reshape(3, 3).T @ w
            mujoco.mj_forward(m, d)
            set_weld_to_current(self.b, d, active=(self.grasp_mode == "weld"))
        else:
            self._park_object()
            d.eq_active[i.grasp_weld] = 0
        self.t = float(self.cfg["task"]["hand"]["weld_s"]) + 1e-9  # grasp already established
        self.tau_ext[:] = 0.0
        self.f_ext[:] = 0.0
        self.log = StepLog()
        self.wbc.reset()
        self.foot0 = {s: (d.site_xpos[i.foot_site[s]].copy(), d.site_xmat[i.foot_site[s]].reshape(3, 3).copy())
                      for s in ("left", "right")}

    # ------------------------------------------------------------------ refs
    def com_target(self) -> np.ndarray:
        """Robot-CoM target that puts the robot+object CoM over the support centre."""
        c = np.array([self.c_des_xy[0], self.c_des_xy[1], self.com_z])
        if self.with_object and (self.d.eq_active[self.i.grasp_weld] == 0 or self.grasp_mode == "weld"):
            p = self.d.xpos[self.i.object_body]
            c[:2] = self.c_des_xy + (self.obj_mass / self.robot_mass) * (self.c_des_xy - p[:2])
        return c

    def posture_at(self, phase: float | None) -> np.ndarray:
        if self.path_q is None or phase is None:
            return self.posture
        ph = float(np.clip(phase, 0.0, 1.0))
        return np.array([np.interp(ph, self.path_p, self.path_q[:, j]) for j in range(self.path_q.shape[1])])

    def pelvis_pose_at(self, phase: float | None) -> tuple[np.ndarray, np.ndarray]:
        """Pelvis pose of the task's IK configuration at this phase (nominal if unknown)."""
        if self.path_pel_p is None or phase is None:
            return self.pelvis_p, self.pelvis_R
        ph = float(np.clip(phase, 0.0, 1.0))
        k = min(int(np.searchsorted(self.path_p, ph, side="right") - 1), len(self.path_p) - 2)
        a = (ph - self.path_p[k]) / (self.path_p[k + 1] - self.path_p[k])
        pos = (1 - a) * self.path_pel_p[k] + a * self.path_pel_p[k + 1]
        R = self.path_pel_R[k] if a < 0.5 else self.path_pel_R[k + 1]  # orientations differ by < 0.1 deg
        return pos, R

    def to_pelvis_frame(self, h: HandRef, phase: float | None = None) -> HandRef:
        """Map a task reference given in the nominal frame to the current pelvis frame.

        The manipulation task is defined relative to the pelvis: hand = T_pelvis(t) T_pelvis_nom^-1
        hand_nom. The reference velocity includes the pelvis motion at the hand point, so the hand
        task does not resist whole-body sway; at the nominal pelvis pose this is the world task."""
        d, i = self.d, self.i
        pp0, pR0 = self.pelvis_pose_at(phase if phase is not None else 0.0)
        Rp = d.xmat[i.pelvis].reshape(3, 3)
        A = Rp @ pR0.T
        pos = d.xpos[i.pelvis] + A @ (h.pos - pp0)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jp, jr, pos, i.pelvis)
        v_pt, w_p = jp @ d.qvel, jr @ d.qvel
        return HandRef(pos=pos, rot=A @ h.rot, vel=v_pt + A @ h.vel, angvel=w_p + A @ h.angvel,
                       acc=A @ h.acc, angacc=A @ h.angacc)

    def refs(self, hand: HandRef | None, phase: float | None = None) -> WBCRefs:
        if self.arm_mode == "neutral":
            hand = None  # arms held by the posture task only
        else:
            hand = self.to_pelvis_frame(hand if hand is not None else self.traj.ref(0.0), phase)
        return WBCRefs(com=self.com_target(), pelvis_rot=self.pelvis_R, torso_rot=self.torso_R,
                       hand=hand, posture=self.posture_at(phase))

    # ------------------------------------------------------------------ step
    def step(self, hand: HandRef | None = None, phase: float | None = None) -> None:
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
        out = self.wbc.compute(d, self.refs(hand, phase), tau_f[self.wbc.fing_act], self.tau_ext, self.f_ext)
        d.ctrl[:] = out.ctrl
        d.xfrc_applied[:] = 0.0
        if self.push is not None:
            t0, dur, F, body = self.push
            if t0 <= self.t < t0 + dur:
                d.xfrc_applied[body, :3] = F
        if self.with_object and self.t >= weld_s and self.grasp_mode != "weld":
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
        gs = self.i.grasp_site[self.side]
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, d, jp, None, gs)
        L.hand_vel.append(jp @ d.qvel)

    def render_frame(self, renderer) -> np.ndarray:
        return renderer.render(self.d)
