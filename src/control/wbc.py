"""Torque-level whole-body QP controller for double-support standing with manipulation.

Decision variables  x = [qacc_r (nv_r), f (8 x 3)]  (robot dofs only; foot point-contact forces
in the world frame at the 4 collision spheres of each foot).

Dynamics (robot rows):   M qacc + h = S^T tau + Jc^T f + tau_ext
  - tau_ext: generalised force of the measured hand-object contact wrench from the previous
    physics step (assumes wrist force/torque sensing; configurable).
  - tau is eliminated: tau_a = M_a qacc + h_a - Jc_a^T f - tau_ext_a.

Equalities:  floating-base rows (6); feet do not accelerate: J_foot qacc + Jdot v = -Kd v_foot (12);
             finger rows with the finger torques fixed by the grasp controller (fingers are
             not optimised by the WBC; see src/manip/hand.py).
Inequalities: 4-facet friction pyramid per contact point with mu_ctrl = factor * mu_sim,
              fz in [fz_min, fz_max]; torque limits on every QP-controlled actuator; joint
              position limits as acceleration bounds over a short horizon.
Cost: weighted task accelerations (PD + feedforward) for robot CoM (via centroidal dynamics),
      pelvis and torso orientation, grasp-site 6-D pose, joint posture; small regularisers.
Solved with ProxQP (dense, warm-started, box constraints).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
import proxsuite

from src.model.build import Built

GRAVITY = np.array([0.0, 0.0, -9.81])
BIG = 1e5


@dataclass
class WBCRefs:
    com: np.ndarray                         # (3,) robot-CoM target (world)
    com_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    com_acc: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pelvis_rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    torso_rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    hand: object | None = None              # src.manip.hand.HandRef or None (posture only)
    posture: np.ndarray | None = None       # (nu,) joint targets in actuator order


@dataclass
class WBCOutput:
    ctrl: np.ndarray        # (nu,) torques to apply (clipped to limits)
    tau_cmd: np.ndarray     # (nu,) torques before clipping
    qacc: np.ndarray
    forces: np.ndarray      # (8, 3)
    status: str
    ok: bool
    solve_time_s: float


def _rot_err(R_ref: np.ndarray, quat_cur: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """World-frame rotation vector e with R_ref = exp([e]) R_cur."""
    qref = np.zeros(4)
    mujoco.mju_mat2Quat(qref, R_ref.reshape(-1))
    res = np.zeros(3)
    mujoco.mju_subQuat(res, qref, quat_cur)
    return R_cur @ res


def external_contact_wrench(b: Built, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generalised force on robot dofs from robot<->object contacts (consistent after mj_step).

    Returns (tau_ext[nv_robot], f_ext_lin (3,) total force on the robot, counters).
    Foot-floor contacts are excluded (they are QP variables); robot self-contacts and
    non-foot robot-floor contacts are counted but not included.
    """
    m, i = b.model, b.idx
    qfrc = np.zeros(m.nv)
    f_lin = np.zeros(3)
    f6 = np.zeros(6)
    counts = {"object": 0, "self": 0, "nonfoot_floor": 0}
    foot = set(i.foot_geoms["left"]) | set(i.foot_geoms["right"])
    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = int(c.geom[0]), int(c.geom[1])
        r1 = m.body_rootid[m.geom_bodyid[g1]] == i.pelvis
        r2 = m.body_rootid[m.geom_bodyid[g2]] == i.pelvis
        if r1 and r2:
            counts["self"] += 1
            continue
        if not (r1 or r2):
            continue
        other = g2 if r1 else g1
        robot_g = g1 if r1 else g2
        if other == i.object_geom:
            counts["object"] += 1
            mujoco.mj_contactForce(m, d, k, f6)
            fr = c.frame.reshape(3, 3)
            fw = fr.T @ f6[:3]
            tw = fr.T @ f6[3:]
            # contact force convention: +fw acts on geom2 (normal points geom1 -> geom2)
            s = 1.0 if robot_g == g2 else -1.0
            mujoco.mj_applyFT(m, d, s * fw, s * tw, c.pos, int(m.geom_bodyid[robot_g]), qfrc)
            f_lin += s * fw
        elif robot_g not in foot:
            counts["nonfoot_floor"] += 1
    return qfrc[: i.nv_robot].copy(), f_lin, counts


class WholeBodyController:
    def __init__(self, b: Built, wcfg: dict):
        self.b = b
        self.cfg = wcfg
        m, i = b.model, b.idx
        self.nv = i.nv_robot
        fing = sorted(set(i.finger_act["left"]) | set(i.finger_act["right"]))
        self.fing_act = np.array(fing, dtype=int)
        self.body_act = np.array([a for a in range(m.nu) if a not in set(fing)], dtype=int)
        self.fing_dof = i.act_dof[self.fing_act]
        self.body_dof = i.act_dof[self.body_act]
        self.cp_geoms = [*i.foot_geoms["left"], *i.foot_geoms["right"]]
        self.cp_body = [int(m.geom_bodyid[g]) for g in self.cp_geoms]
        self.nc = len(self.cp_geoms)
        mu_sim = float(np.min([m.geom_friction[g, 0] for g in self.cp_geoms]))
        self.mu = wcfg["mu_ctrl_factor"] * mu_sim
        self.mass = float(m.body_subtreemass[i.pelvis])
        self.nf = 3 * self.nc
        self.n = self.nv + self.nf
        self.n_eq = 6 + 12 + len(self.fing_dof)
        self.foot_min = float(wcfg.get("foot_fz_min", 0.0))
        self.n_in = 4 * self.nc + len(self.body_act) + 2
        self.reset()
        self.tau_max = i.tau_max
        # joint ranges for body actuated dofs
        self.body_qadr = np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in self.body_act])
        self.body_range = np.array([m.jnt_range[m.actuator_trnid[a, 0]] for a in self.body_act])
        self.act_qadr = np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
        # model-based joint friction compensation (the simulated joints have dry friction,
        # frictionloss; the controller is assumed to know it)
        fc = wcfg.get("friction_comp", {})
        self.fc_on = bool(fc.get("enabled", False))
        self.fc_h = float(fc.get("horizon_s", 0.02))
        self.fc_eps = float(fc.get("v_eps", 0.02))
        self.fc_loss = m.dof_frictionloss[self.body_dof].copy()
        # friction pyramid rows (constant)
        Cf = np.zeros((4 * self.nc, self.nf))
        for k in range(self.nc):
            r, c0 = 4 * k, 3 * k
            Cf[r, [c0, c0 + 2]] = [1.0, -self.mu]
            Cf[r + 1, [c0, c0 + 2]] = [-1.0, -self.mu]
            Cf[r + 2, [c0 + 1, c0 + 2]] = [1.0, -self.mu]
            Cf[r + 3, [c0 + 1, c0 + 2]] = [-1.0, -self.mu]
        self.Cf = Cf
        self.f_nom = np.tile([0.0, 0.0, self.mass * 9.81 / self.nc], self.nc)
        # scratch
        self._M = np.zeros((m.nv, m.nv))
        self._jp = np.zeros((3, m.nv))
        self._jr = np.zeros((3, m.nv))
        self._jpd = np.zeros((3, m.nv))
        self._jrd = np.zeros((3, m.nv))

    def reset(self) -> None:
        """Fresh solver (no warm start carried over between trials)."""
        self.qp = self._new_qp()
        self._init = False
        self.last_x = None

    def _new_qp(self, cold: bool = False):
        qp = proxsuite.proxqp.dense.QP(self.n, self.n_eq, self.n_in, True)
        qp.settings.eps_abs = self.cfg["solver"]["eps_abs"]
        qp.settings.max_iter = self.cfg["solver"]["max_iter"]
        qp.settings.initial_guess = (proxsuite.proxqp.InitialGuess.NO_INITIAL_GUESS if cold
                                     else proxsuite.proxqp.InitialGuess.WARM_START_WITH_PREVIOUS_RESULT)
        qp.settings.verbose = False
        return qp

    # ---------------------------------------------------------------- helpers
    def _jac_point(self, d, point, body):
        mujoco.mj_jac(self.b.model, d, self._jp, self._jr, point, body)
        return self._jp[:, : self.nv].copy(), self._jr[:, : self.nv].copy()

    def _jacdot_v(self, d, point, body, v):
        mujoco.mj_jacDot(self.b.model, d, self._jpd, self._jrd, point, body)
        return self._jpd[:, : self.nv] @ v, self._jrd[:, : self.nv] @ v

    # ---------------------------------------------------------------- main
    def compute(self, d: mujoco.MjData, refs: WBCRefs, tau_fingers: np.ndarray,
                tau_ext: np.ndarray | None = None, f_ext_lin: np.ndarray | None = None) -> WBCOutput:
        """Call after mj_step1 (positions/velocities current) and mj_subtreeVel."""
        m, i, c = self.b.model, self.b.idx, self.cfg
        nv, nf = self.nv, self.nf
        v = d.qvel[:nv].copy()
        if tau_ext is None or not c["use_object_wrench"]:
            tau_ext = np.zeros(nv)
            f_ext_lin = np.zeros(3)

        mujoco.mj_fullM(m, d, self._M)
        M = self._M[:nv, :nv]
        h = d.qfrc_bias[:nv] - d.qfrc_passive[:nv]

        # foot contact point Jacobians (sphere bottoms)
        Jc = np.zeros((nf, nv))
        for k, (g, bd) in enumerate(zip(self.cp_geoms, self.cp_body)):
            p = d.geom_xpos[g].copy()
            p[2] -= m.geom_size[g, 0]
            Jc[3 * k: 3 * k + 3] = self._jac_point(d, p, bd)[0]

        # ---------------- equalities
        A = np.zeros((self.n_eq, self.n))
        bq = np.zeros(self.n_eq)
        A[:6, :nv] = M[:6]
        A[:6, nv:] = -Jc[:, :6].T
        bq[:6] = -h[:6] + tau_ext[:6]
        r = 6
        for s in ("left", "right"):
            site = i.foot_site[s]
            body = i.foot_body[s]
            mujoco.mj_jacSite(m, d, self._jp, self._jr, site)
            Jf = np.vstack([self._jp[:, :nv], self._jr[:, :nv]])
            dl, da = self._jacdot_v(d, d.site_xpos[site], body, v)
            vf = Jf @ v
            A[r: r + 6, :nv] = Jf
            bq[r: r + 6] = -np.concatenate([dl, da]) - c["foot_damping"] * vf
            r += 6
        nfd = len(self.fing_dof)
        if nfd:
            A[r: r + nfd, :nv] = M[self.fing_dof]
            A[r: r + nfd, nv:] = -Jc[:, self.fing_dof].T
            bq[r: r + nfd] = tau_fingers - h[self.fing_dof] + tau_ext[self.fing_dof]

        # ---------------- inequalities
        C = np.zeros((self.n_in, self.n))
        lo = np.full(self.n_in, -BIG)
        up = np.zeros(self.n_in)
        C[: 4 * self.nc, nv:] = self.Cf
        rr = 4 * self.nc
        tm = self.tau_max[self.body_act]
        hb = h[self.body_dof]
        te = tau_ext[self.body_dof]
        # friction compensation, direction from current velocity + previous QP acceleration
        if self.fc_on:
            qacc_prev = self.last_x[:nv][self.body_dof] if self.last_x is not None else 0.0
            tfc = self.fc_loss * np.tanh((v[self.body_dof] + qacc_prev * self.fc_h) / self.fc_eps)
        else:
            tfc = np.zeros(len(self.body_dof))
        te = te - tfc  # tau_cmd = M qacc + h - Jc^T f - tau_ext + tfc must lie within the limits
        nb = len(self.body_dof)
        C[rr: rr + nb, :nv] = M[self.body_dof]
        C[rr: rr + nb, nv:] = -Jc[:, self.body_dof].T
        lo[rr: rr + nb] = -tm - hb + te
        up[rr: rr + nb] = tm - hb + te
        # per-foot minimum total normal force (neither foot is ever nearly unloaded)
        half = self.nc // 2
        for j in range(2):
            C[rr + nb + j, nv + 3 * half * j + 2: nv + 3 * half * (j + 1): 3] = 1.0
            lo[rr + nb + j] = self.foot_min
            up[rr + nb + j] = BIG

        # ---------------- box
        lbox = np.full(self.n, -BIG)
        ubox = np.full(self.n, BIG)
        hz = c["joint_limit_horizon"]
        mg = c["joint_limit_margin"]
        q = d.qpos[self.body_qadr]
        qd = v[self.body_dof]
        qlo = self.body_range[:, 0] + mg
        qhi = self.body_range[:, 1] - mg
        a_lo = 2.0 * (qlo - q - qd * hz) / hz**2
        a_hi = 2.0 * (qhi - q - qd * hz) / hz**2
        a_lo = np.minimum(a_lo, 0.0)   # if already outside, allow moving back in
        a_hi = np.maximum(a_hi, 0.0)
        lbox[self.body_dof] = a_lo
        ubox[self.body_dof] = a_hi
        lbox[nv + 2:: 3] = c["fz_min"]
        ubox[nv + 2:: 3] = c["fz_max"]

        # ---------------- cost
        rows, rhs, wts = [], [], []
        tk = c["tasks"]
        # CoM via centroidal dynamics: M c_dd = sum f + f_ext + M g
        com = d.subtree_com[i.pelvis].copy()
        comv = d.subtree_linvel[i.pelvis].copy()
        kp, kd = np.asarray(tk["com"]["kp"]), np.asarray(tk["com"]["kd"])
        cdd = refs.com_acc + kp * (refs.com - com) + kd * (refs.com_vel - comv)
        Ac = np.zeros((3, self.n))
        for k in range(self.nc):
            Ac[:, nv + 3 * k: nv + 3 * k + 3] = np.eye(3) / self.mass
        rows.append(Ac)
        rhs.append(cdd - GRAVITY - f_ext_lin / self.mass)
        wts.append(np.asarray(tk["com"]["weight"], float) * np.ones(3))
        # pelvis / torso orientation
        for name, body, Rref in (("pelvis", i.pelvis, refs.pelvis_rot), ("torso", i.torso, refs.torso_rot)):
            _, Jr = self._jac_point(d, d.xpos[body], body)
            _, dr = self._jacdot_v(d, d.xpos[body], body, v)
            e = _rot_err(Rref, d.xquat[body], d.xmat[body].reshape(3, 3))
            w = Jr @ v
            Ar = np.zeros((3, self.n))
            Ar[:, :nv] = Jr
            rows.append(Ar)
            rhs.append(tk[name]["kp"] * e - tk[name]["kd"] * w - dr)
            wts.append(tk[name]["weight"] * np.ones(3))
        # hand
        if refs.hand is not None:
            side = self.b.cfg["model"]["robot"]["manip_hand"]
            gs = i.grasp_site[side]
            body = int(m.site_bodyid[gs])
            mujoco.mj_jacSite(m, d, self._jp, self._jr, gs)
            Jh = np.vstack([self._jp[:, :nv], self._jr[:, :nv]])
            dl, da = self._jacdot_v(d, d.site_xpos[gs], body, v)
            vh = Jh @ v
            Rcur = d.site_xmat[gs].reshape(3, 3)
            qcur = np.zeros(4)
            mujoco.mju_mat2Quat(qcur, d.site_xmat[gs])
            e_r = _rot_err(refs.hand.rot, qcur, Rcur)
            kp, kd = np.asarray(tk["hand"]["kp"]), np.asarray(tk["hand"]["kd"])
            a_lin = refs.hand.acc + kp[:3] * (refs.hand.pos - d.site_xpos[gs]) + kd[:3] * (refs.hand.vel - vh[:3])
            a_ang = refs.hand.angacc + kp[3:] * e_r + kd[3:] * (refs.hand.angvel - vh[3:])
            Ah = np.zeros((6, self.n))
            Ah[:, :nv] = Jh
            rows.append(Ah)
            rhs.append(np.concatenate([a_lin, a_ang]) - np.concatenate([dl, da]))
            wts.append(np.asarray(tk["hand"]["weight"], float))
        # posture (body actuated joints)
        if refs.posture is not None:
            qref = refs.posture[self.body_act]
            Ap = np.zeros((len(self.body_dof), self.n))
            Ap[np.arange(len(self.body_dof)), self.body_dof] = 1.0
            rows.append(Ap)
            rhs.append(tk["posture"]["kp"] * (qref - q) - tk["posture"]["kd"] * qd)
            wts.append(tk["posture"]["weight"] * np.ones(len(self.body_dof)))
        Aall = np.vstack(rows)
        ball = np.concatenate(rhs)
        wall = np.concatenate(wts)
        AW = Aall.T * wall
        H = AW @ Aall
        g = -AW @ ball
        H[np.arange(nv), np.arange(nv)] += tk["reg_qacc"]
        H[nv:, nv:] += tk["reg_force"] * np.eye(nf)
        g[nv:] += -tk["reg_force"] * self.f_nom

        # ---------------- solve
        if not self._init:
            self.qp.init(H, g, A, bq, C, lo, up, lbox, ubox)
            self._init = True
        else:
            self.qp.update(H=H, g=g, A=A, b=bq, C=C, l=lo, u=up, l_box=lbox, u_box=ubox)
        self.qp.solve()
        st = self.qp.results.info.status
        ok = st == proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED and np.all(np.isfinite(self.qp.results.x))
        if not ok:
            # one cold-start retry on a fresh solver (a failed solve corrupts the warm start)
            self.qp = self._new_qp(cold=True)
            self.qp.init(H, g, A, bq, C, lo, up, lbox, ubox)
            self.qp.solve()
            st = self.qp.results.info.status
            ok = st == proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED and np.all(np.isfinite(self.qp.results.x))
            self.qp.settings.initial_guess = proxsuite.proxqp.InitialGuess.WARM_START_WITH_PREVIOUS_RESULT
        x = self.qp.results.x.copy()
        if not ok or not np.all(np.isfinite(x)):
            ok = False
            x = self.last_x if self.last_x is not None else np.concatenate([np.zeros(nv), self.f_nom])
        self.last_x = x
        qacc = x[:nv]
        f = x[nv:]
        tau_cmd = np.zeros(m.nu)
        tau_cmd[self.body_act] = M[self.body_dof] @ qacc + hb - Jc[:, self.body_dof].T @ f - te
        tau_cmd[self.fing_act] = tau_fingers
        ctrl = np.clip(tau_cmd, -self.tau_max, self.tau_max)
        return WBCOutput(ctrl=ctrl, tau_cmd=tau_cmd, qacc=qacc, forces=f.reshape(-1, 3), status=str(st), ok=ok,
                         solve_time_s=float(self.qp.results.info.solve_time) * 1e-6)
