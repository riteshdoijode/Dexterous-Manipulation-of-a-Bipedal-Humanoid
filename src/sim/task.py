"""Manipulation-task episode: in-grasp reorientation under balance control, optional push.

Timeline (t measured from the start of the trial, robot at the settled nominal hold state):
    [0, pre_s)            hold
    [pre_s, ...)          manipulation: phase p advances with p_dot = s(t) / T_nom
    completion            p reaches 1 (completion_time = t_complete - pre_s)
    [+post_s]             hold at the presentation pose, then the episode ends
    timeout_s             episode ends regardless (not completed -> task failure)

s(t) comes from a policy: constant (baselines A, B) or the margin-aware scheduler (C).
s is clipped to [s_min, 1] and rate-limited (|ds/dt| <= s_rate).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot


@dataclass
class Push:
    t0: float          # [s] onset, measured from the start of manipulation
    duration: float    # [s]
    force: np.ndarray  # (3,) [N], world frame
    body: int


class ConstantS:
    def __init__(self, s: float):
        self.s = float(s)

    def reset(self, ep) -> None:
        pass

    def __call__(self, ep, p: float, t_manip: float) -> float:
        return self.s


def _angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(Ra.T @ Rb).as_rotvec())))


def run_task(ep, cfg: dict, policy, push: Push | None = None, frames_cb=None, margin_fn=None,
             margin_threshold: float | None = None) -> dict:
    """Run one task episode from the settled nominal hold state. Returns metrics (dict)."""
    tc = cfg["task"]["reorient"]
    ev = cfg["eval"]
    T_nom = float(tc["T_nom_s"])
    s_min, s_rate = float(tc["s_min"]), float(tc["s_rate"])
    pre_s, post_s, timeout_s = ev["episode"]["pre_s"], ev["episode"]["post_s"], ev["episode"]["timeout_s"]
    fall_cfg = ev["fall"]
    m, d, i = ep.m, ep.d, ep.i
    dt = m.opt.timestep
    ep.reset_state(ep.q_nom, np.zeros(m.nv))
    policy.reset(ep)
    ep.push = None
    if push is not None:
        ep.push = (pre_s + push.t0 + ep.t, push.duration, np.asarray(push.force, float), push.body)
    t_start = ep.t
    pz0 = float(d.xpos[i.pelvis][2])
    foot0 = {s: d.site_xpos[i.foot_site[s]].copy() for s in ("left", "right")}
    R_obj0 = d.xmat[i.object_body].reshape(3, 3).copy()
    R_target = Rot.from_rotvec(np.asarray(tc["axis"], float) / np.linalg.norm(tc["axis"]) * np.radians(tc["theta_deg"])).as_matrix() @ R_obj0
    p, s, pdot = 0.0, 0.0, 0.0
    t_complete = None
    energy = 0.0
    peak_ratio, peak_abs = 0.0, 0.0
    fall, fall_reason, dropped = False, "", False
    min_margin = np.inf
    n_m, n_m_ok = 0, 0
    s_trace = []
    n_max = int(round(timeout_s / dt))
    k = 0
    for k in range(n_max):
        t = ep.t - t_start
        tm = t - pre_s
        if tm >= 0 and t_complete is None:
            s_cmd = float(np.clip(policy(ep, p, tm), s_min, 1.0))
            if s == 0.0:
                s = s_cmd if tm == 0 else min(s_cmd, s_rate * dt)
            s_new = float(np.clip(s_cmd, s - s_rate * dt, s + s_rate * dt))
            sdot = (s_new - s) / dt
            s = s_new
            pdot = s / T_nom
            pddot = sdot / T_nom
            p = min(1.0, p + pdot * dt)
            href = ep.traj.ref(p, pdot if p < 1.0 else 0.0, pddot if p < 1.0 else 0.0)
            if p >= 1.0:
                t_complete = t
        else:
            href = ep.traj.ref(p)
        if k % 25 == 0:
            s_trace.append((round(t, 3), round(s, 4), round(p, 4)))
        ep.step(hand=href, phase=p)
        if frames_cb is not None:
            frames_cb(ep, k)
        # energy, torque
        tau = ep.log.tau_cmd[-1]
        qv = ep.log.qvel_act[-1]
        energy += float(np.sum(np.abs(np.clip(tau, -i.tau_max, i.tau_max) * qv))) * dt
        r = np.abs(np.clip(tau, -i.tau_max, i.tau_max)) / i.tau_max
        peak_ratio = max(peak_ratio, float(r[ep.wbc.body_act].max()))
        peak_abs = max(peak_abs, float(np.abs(tau[ep.wbc.body_act]).max()))
        if margin_fn is not None and tm >= 0 and k % 10 == 0:
            mv = float(margin_fn(ep, s, p))
            min_margin = min(min_margin, mv)
            n_m += 1
            n_m_ok += int(margin_threshold is not None and mv >= margin_threshold)
        if k % 10 == 0:
            if d.xpos[i.pelvis][2] < pz0 - fall_cfg["pelvis_drop_m"]:
                fall, fall_reason = True, "pelvis_drop"
            elif ep.log.tilt_deg[-1] > fall_cfg["tilt_deg"]:
                fall, fall_reason = True, "tilt"
            elif max(abs(d.site_xpos[i.foot_site[s_]][2] - foot0[s_][2]) for s_ in ("left", "right")) > fall_cfg["foot_lift_m"]:
                fall, fall_reason = True, "foot_lift"
            elif ep.log.nonfoot_floor[-1] > 0:
                fall, fall_reason = True, "body_floor_contact"
            if fall:
                break
            P = i.palm_body[ep.side]
            rel = d.xmat[P].reshape(3, 3).T @ (d.xpos[i.object_body] - d.xpos[P])
            if (np.linalg.norm(rel - ep.snapshot["obj_rel_pos"]) > ev["drop"]["max_slip_m"]
                    or d.xpos[i.object_body][2] < ev["drop"]["min_height_m"]):
                dropped = True
        if t_complete is not None and t - t_complete >= post_s:
            break
    R_obj = d.xmat[i.object_body].reshape(3, 3)
    orient_err = _angle_deg(R_target, R_obj)
    completed = t_complete is not None
    success = bool(completed and not fall and not dropped and orient_err <= ev["success"]["orient_tol_deg"])
    return {
        "fall": fall, "fall_reason": fall_reason, "dropped": dropped, "completed": completed,
        "completion_time_s": (t_complete - pre_s) if completed else None,
        "orient_err_deg": orient_err, "success": success, "energy_J": energy,
        "peak_tau_ratio": peak_ratio, "peak_tau_Nm": peak_abs,
        "min_margin": (None if not np.isfinite(min_margin) else min_margin),
        "margin_samples": n_m, "margin_samples_ge_threshold": n_m_ok, "margin_threshold": margin_threshold,
        "qp_failures": int(np.sum(~np.asarray(ep.log.qp_ok))),
        "t_end_s": ep.t - t_start, "s_trace": s_trace,
    }
