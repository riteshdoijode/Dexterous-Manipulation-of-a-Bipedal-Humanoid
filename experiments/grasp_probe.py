"""Grasp feasibility probe: does the hand hold the object through the task motion?

Isolates hand/object contact from balance. The robot's body and arm are driven kinematically
along a Cartesian IK waypoint path of the reorientation task (hold -> present with a 90 deg
roll about the forward axis): at each step their position and path velocity are imposed and
gravity/Coriolis on these dofs are cancelled inside the step (mj_step1 -> qfrc_applied ->
mj_step2); robot geoms outside the hand do not collide. Only fingers and object are dynamic.

History: a first version imposed positions but let the free-floating robot sag under gravity
inside each step, so the hand dropped ~g*dt^2 per step and was then teleported back. That made
every friction grasp slip and was the cause of the "Dex3 cannot hold" result reported earlier
(see STATUS.md).

Phases: weld while fingers close (weld_s) -> static hold (until t_hold) -> task motion
(t_move) -> final hold (1 s). Reported per run:
  static_drift_mm  object displacement in the palm frame during the static hold
  max_drift_mm     maximum displacement after grasp settle (whole run)
  max_rot_deg      maximum relative rotation after settle
  dropped          max_drift_mm > drop_mm

Usage: uv run python experiments/grasp_probe.py [--quick] [--tag NAME]
"""
from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool

import mujoco
import numpy as np

from src.balance.init_state import foot_reference, stance_ik
from src.common.config import RESULTS_DIR, deep_update, load_config
from src.common.provenance import provenance
from src.manip.hand import make_grasp, object_relative_pose, place_object_at_grasp, set_weld_to_current, trajectory_from_cfg
from src.model.build import build_model, reset_to_stand

CONTACT_OPTIONS = {
    "default": {},
    "impratio10_elliptic": {"impratio": 10.0, "cone": 1},
    "noslip20": {"noslip_iterations": 20},
}
# Positive control: weld never released. Validates the harness (drift should be ~0).
CONTROL_OPTIONS = ("weld_control",)


def _bent_init(b, cfg):
    d = mujoco.MjData(b.model)
    reset_to_stand(b, d)
    q0 = d.qpos.copy()
    leg = cfg["task"]["stance"]["init_leg"]
    for base in (7, 13):
        q0[base + 0] = leg["hip_pitch"]
        q0[base + 3] = leg["knee"]
        q0[base + 4] = leg["ankle_pitch"]
    return q0


def waypoint_path(b, cfg, n_way: int = 25):
    fr = foot_reference(b)
    q0 = _bent_init(b, cfg)
    traj = trajectory_from_cfg(cfg)
    pz = cfg["task"]["stance"]["pelvis_height"]
    side = cfg["task"]["hand"]["side"]
    Q, errs, qprev = [], [], q0
    for w in range(n_way + 1):
        r = traj.ref(w / n_way)
        q, info = stance_ik(b, fr.support_center, pz, hand_targets={side: (r.pos, r.rot)}, q_init=qprev, posture_q=q0,
                            iters=400 if w == 0 else 100, foot_ref=fr)
        Q.append(q)
        errs.append(info["hand_err"][0])
        qprev = q
    return np.array(Q), float(max(errs))


def _rel_quat(d, b1, b2):
    qi = np.zeros(4)
    mujoco.mju_negQuat(qi, d.xquat[b1])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qi, d.xquat[b2])
    return q


def _quat_angle_deg(qa, qb):
    """Angle of the rotation taking qa to qb."""
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(qa, qb)), -1.0, 1.0))))


def run_one(args):
    cfg, mass, opt_name, squeeze_scale, t_hold, t_move, drop_mm = args
    hand = cfg["model"]["robot"]["hand"]
    cfg = deep_update(cfg, {"task": {"hand": {hand: {"squeeze_scale": squeeze_scale}}}})
    b = build_model(cfg, object_mass=mass)
    m, i = b.model, b.idx
    for k, v in CONTACT_OPTIONS.get(opt_name, {}).items():
        setattr(m.opt, k, v)
    keep_weld = opt_name in CONTROL_OPTIONS
    Q, ik_err = waypoint_path(b, cfg)
    side = cfg["task"]["hand"]["side"]
    grasp = make_grasp(b, cfg, side)
    d = mujoco.MjData(m)
    reset_to_stand(b, d)
    d.qpos[: i.nq_robot] = Q[0][: i.nq_robot]
    place_object_at_grasp(b, d, side)
    set_weld_to_current(b, d, active=True)

    weld_s = cfg["task"]["hand"]["weld_s"]
    settle_t = weld_s + 0.1
    t_end = t_hold + t_move + 1.0
    nonf = np.setdiff1d(np.arange(i.nq_robot), grasp.qadr)
    vmask = np.isin(np.arange(i.nv_robot), grasp.dof)
    n_way = len(Q) - 1
    ref_pos = ref_q = None
    static_drift = max_drift = max_rot = 0.0
    dt = m.opt.timestep

    def q_at(tt):
        u = np.clip((tt - t_hold) / t_move, 0.0, 1.0)
        x = u * n_way
        w0 = min(int(x), n_way - 1)
        fr_ = x - w0
        return (1 - fr_) * Q[w0] + fr_ * Q[w0 + 1]

    # Isolate the hand: only geoms in the manipulating hand subtree (palm body and below)
    # collide; the rest of the robot (feet included) does not, so floor contact cannot
    # move the driven body.
    palm = i.palm_body[side]
    def _in_hand(body):
        while body != 0:
            if body == palm:
                return True
            body = m.body_parentid[body]
        return False
    for g in range(m.ngeom):
        bd = m.geom_bodyid[g]
        if m.body_rootid[bd] == i.pelvis and not _in_hand(bd):
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
    driven = np.setdiff1d(np.arange(i.nv_robot), grasp.dof)

    vk = np.zeros(m.nv)
    for k in range(int(round(t_end / dt))):
        t = k * dt
        qk, qn = q_at(t), q_at(t + dt)
        # Kinematic drive with path-consistent velocities (not position teleporting).
        mujoco.mj_differentiatePos(m, vk, dt, qk, qn)
        d.qpos[nonf] = qk[nonf]
        d.qvel[: i.nv_robot] = np.where(vmask, d.qvel[: i.nv_robot], vk[: i.nv_robot])
        d.ctrl[:] = 0.0
        d.ctrl[grasp.act] = grasp.torques(d, t)
        if t >= weld_s and not keep_weld:
            d.eq_active[i.grasp_weld] = 0
        # Driven (non-finger) robot dofs: cancel gravity/Coriolis inside the step, so the
        # arm/body follow the prescribed path instead of sagging under gravity each step.
        mujoco.mj_step1(m, d)
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[driven] = d.qfrc_bias[driven]
        mujoco.mj_step2(m, d)
        pos, _ = object_relative_pose(b, d, side)
        qrel = _rel_quat(d, i.palm_body[side], i.object_body)
        if ref_pos is None and t >= settle_t:
            ref_pos, ref_q = pos.copy(), qrel.copy()
        if ref_pos is not None:
            dr = 1000 * float(np.linalg.norm(pos - ref_pos))
            max_drift = max(max_drift, dr)
            max_rot = max(max_rot, _quat_angle_deg(ref_q, qrel))
            if t <= t_hold:
                static_drift = dr
    return {
        "mass_kg": mass,
        "contact_option": opt_name,
        "squeeze_scale": squeeze_scale,
        "ik_max_hand_err_m": ik_err,
        "static_drift_mm": static_drift,
        "max_drift_mm": max_drift,
        "max_rot_deg": max_rot,
        "dropped": bool(max_drift > drop_mm),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config()
    masses = [0.5] if args.quick else [0.5, 1.0, 2.0]
    opts = ["default", "weld_control"] if args.quick else [*CONTACT_OPTIONS, *CONTROL_OPTIONS]
    squeezes = [1.0] if args.quick else [1.0, 2.0]
    t_hold, t_move, drop_mm = 2.0, 1.0, 20.0
    jobs = [(cfg, ms, o, sq, t_hold, t_move, drop_mm) for ms, o, sq in itertools.product(masses, opts, squeezes)]
    with Pool(min(args.workers, len(jobs))) as pool:
        rows = pool.map(run_one, jobs)
    for r in rows:
        print(f"mass={r['mass_kg']:.1f} opt={r['contact_option']:<20s} squeeze x{r['squeeze_scale']:.0f}: "
              f"static drift {r['static_drift_mm']:7.1f} mm | max drift {r['max_drift_mm']:7.1f} mm | "
              f"max rot {r['max_rot_deg']:6.1f} deg | dropped={r['dropped']}")
    hand = cfg["model"]["robot"]["hand"]
    tag = args.tag or hand
    out = RESULTS_DIR / "grasp_probe" / f"{tag}{'_quick' if args.quick else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"provenance": provenance(cfg), "hand": hand,
                   "protocol": {"t_hold_s": t_hold, "t_move_s": t_move, "drop_mm": drop_mm,
                               "weld_s": cfg["task"]["hand"]["weld_s"], "arm": "kinematic (Cartesian IK waypoints)"},
                   "runs": rows}, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
