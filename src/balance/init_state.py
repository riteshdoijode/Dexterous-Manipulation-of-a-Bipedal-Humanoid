"""Whole-body initial states via mink IK.

- ``stance_ik``: feet fixed flat at their nominal poses, COM (robot-only,
  ``subtree_com[1]``) at a horizontal target, pelvis height and orientation,
  torso upright, optional grasp-site pose targets, and posture regularisation.
- ``com_velocity_qdot``: the mass-weighted least-norm joint velocity that gives
  a prescribed COM velocity while both feet stay still (closed-form KKT solve).
"""
from __future__ import annotations

from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from src.model.build import Built, reset_to_stand


@dataclass
class FootRef:
    pos: dict[str, np.ndarray]
    rot: dict[str, np.ndarray]
    support_center: np.ndarray       # (2,) xy centre of all foot contact points
    contact_points: np.ndarray       # (8, 3) world positions of the sphere bottoms
    sole_z: float                    # world z of the contact sphere bottoms


def foot_reference(b: Built) -> FootRef:
    """Foot site poses and contact points in the stand keyframe (feet flat on the floor)."""
    m, i = b.model, b.idx
    d = mujoco.MjData(m)
    reset_to_stand(b, d)
    pos = {s: d.site_xpos[i.foot_site[s]].copy() for s in ("left", "right")}
    rot = {s: d.site_xmat[i.foot_site[s]].reshape(3, 3).copy() for s in ("left", "right")}
    pts = []
    for s in ("left", "right"):
        for g in i.foot_geoms[s]:
            p = d.geom_xpos[g].copy()
            p[2] -= m.geom_size[g, 0]
            pts.append(p)
    pts = np.array(pts)
    # The menagerie keyframe sinks the soles ~1.9 mm into the floor; place them exactly on it.
    dz = -float(pts[:, 2].mean())
    for s in pos:
        pos[s][2] += dz
    pts[:, 2] += dz
    return FootRef(pos=pos, rot=rot, support_center=pts[:, :2].mean(axis=0), contact_points=pts, sole_z=float(pts[:, 2].mean()))


def _se3(pos: np.ndarray, rot: np.ndarray) -> mink.SE3:
    return mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot), pos)


def _subtree_collision_geoms(m: mujoco.MjModel, root_body: int) -> list[int]:
    out = []
    for g in range(m.ngeom):
        if not m.geom_contype[g] and not m.geom_conaffinity[g]:
            continue
        bd = m.geom_bodyid[g]
        while bd not in (0, root_body):
            bd = m.body_parentid[bd]
        if bd == root_body:
            out.append(g)
    return out


def arm_trunk_geom_pairs(b: Built, side: str) -> list:
    """(arm subtree collision geoms, trunk collision geoms) for mink's CollisionAvoidanceLimit."""
    m = b.model
    sh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_shoulder_pitch_link")
    arm = _subtree_collision_geoms(m, sh)
    trunk_bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link")}
    trunk = [g for g in range(m.ngeom) if m.geom_bodyid[g] in trunk_bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
    return [(arm, trunk)]


def stance_ik(
    b: Built,
    com_xy: np.ndarray,
    pelvis_z: float,
    hand_targets: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    q_init: np.ndarray | None = None,
    posture_q: np.ndarray | None = None,
    iters: int = 400,
    dt: float = 0.02,
    tol: float = 1e-5,
    foot_ref: FootRef | None = None,
    avoid_self_collision: bool = True,
    posture_cost: float | np.ndarray = 0.05,
) -> tuple[np.ndarray, dict]:
    """Solve for a robot configuration. Returns (qpos, info), where qpos has full model size."""
    m = b.model
    fr = foot_ref or foot_reference(b)
    d = mujoco.MjData(m)
    reset_to_stand(b, d)
    q0 = d.qpos.copy() if q_init is None else q_init.copy()
    conf = mink.Configuration(m, q0)

    feet = []
    for s in ("left", "right"):
        t = mink.FrameTask(f"{s}_foot", "site", position_cost=100.0, orientation_cost=100.0)
        t.set_target(_se3(fr.pos[s], fr.rot[s]))
        feet.append(t)
    com = mink.ComTask(cost=np.array([20.0, 20.0, 0.0]))
    com.set_target(np.array([com_xy[0], com_xy[1], 0.0]))
    pelvis = mink.FrameTask("pelvis", "body", position_cost=np.array([0.0, 0.0, 10.0]), orientation_cost=10.0)
    pelvis.set_target(_se3(np.array([0.0, 0.0, pelvis_z]), np.eye(3)))
    torso = mink.FrameTask("torso_link", "body", position_cost=0.0, orientation_cost=5.0)
    torso.set_target(_se3(np.zeros(3), np.eye(3)))
    posture = mink.PostureTask(m, cost=posture_cost)
    posture.set_target(q0 if posture_q is None else posture_q)
    tasks = [*feet, com, pelvis, torso, posture]
    hand_tasks = []
    for side, (p, R) in (hand_targets or {}).items():
        t = mink.FrameTask(f"{side}_grasp_site", "site", position_cost=20.0, orientation_cost=5.0)
        t.set_target(_se3(np.asarray(p, float), np.asarray(R, float)))
        tasks.append(t)
        hand_tasks.append(t)
    limits = [mink.ConfigurationLimit(m, min_distance_from_limits=0.02)]
    if avoid_self_collision:
        for side in (hand_targets or {}):
            limits.append(mink.CollisionAvoidanceLimit(m, arm_trunk_geom_pairs(b, side),
                                                       minimum_distance_from_collisions=0.01,
                                                       collision_detection_distance=0.06))

    for k in range(iters):
        vel = mink.solve_ik(conf, tasks, dt, solver="daqp", damping=1e-3, limits=limits)
        # never move the object's free joint
        vel[b.idx.obj_dadr:] = 0.0
        conf.integrate_inplace(vel, dt)
        if np.linalg.norm(vel) * dt < tol:
            break
    q = conf.q.copy()
    info = {
        "iters": k + 1,
        "foot_err": max(float(np.linalg.norm(t.compute_error(conf))) for t in feet),
        "com_err": float(np.linalg.norm(com.compute_error(conf)[:2])),
        "pelvis_z_err": float(abs(conf.data.xpos[b.idx.pelvis][2] - pelvis_z)),
        "hand_err": [float(np.linalg.norm(t.compute_error(conf))) for t in hand_tasks],
    }
    return q, info


def com_velocity_qdot(b: Built, data: mujoco.MjData, v_com: np.ndarray, object_mass: float = 0.0,
                      hand: tuple[int, np.ndarray] | None = None, qd_prior: np.ndarray | None = None) -> np.ndarray:
    """Mass-weighted least-norm robot qvel such that both feet are still, the CoM of
    robot (+ rigidly held object of ``object_mass``, attached to the manipulating palm)
    moves at ``v_com``, and optionally the grasp site moves with a prescribed 6-D twist
    ``hand = (site_id, [v_lin, w])``.

    Returns a full-size qvel (object dofs zero; set them from the palm motion separately).
    """
    m, i = b.model, b.idx
    nv = i.nv_robot
    mujoco.mj_forward(m, data)
    rows, rhs = [], []
    for s in ("left", "right"):
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, data, jp, jr, i.foot_site[s])
        rows += [jp[:, :nv], jr[:, :nv]]
        rhs.append(np.zeros(6))
    jc = np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, data, jc, 1)
    Mr = float(m.body_subtreemass[1])
    J = Mr * jc[:, :nv]
    if object_mass > 0:
        side = b.cfg["model"]["robot"]["manip_hand"]
        jo = np.zeros((3, m.nv))
        mujoco.mj_jac(m, data, jo, None, data.xpos[i.object_body], i.palm_body[side])
        J = J + object_mass * jo[:, :nv]
    rows.append(J / (Mr + object_mass))
    rhs.append(np.asarray(v_com, float))
    if hand is not None:
        site, tw = hand
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, data, jp, jr, site)
        rows += [jp[:, :nv], jr[:, :nv]]
        rhs.append(np.asarray(tw, float))
    A = np.vstack(rows)
    rhs = np.concatenate(rhs)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, data, M)
    Mrr = M[:nv, :nv]
    # min 1/2 (qd - qd0)^T M (qd - qd0)  s.t. A qd = rhs
    #   ->  qd = qd0 + M^-1 A^T (A M^-1 A^T)^-1 (rhs - A qd0)
    qd0 = np.zeros(nv) if qd_prior is None else np.asarray(qd_prior, float)[:nv]
    MinvAT = np.linalg.solve(Mrr, A.T)
    lam = np.linalg.lstsq(A @ MinvAT, rhs - A @ qd0, rcond=None)[0]
    qd = np.zeros(m.nv)
    qd[:nv] = qd0 + MinvAT @ lam
    return qd
