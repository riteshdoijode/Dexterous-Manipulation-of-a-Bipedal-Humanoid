"""Build the MuJoCo model: Unitree G1 (+ Dex3-1 hands) + table + free object.

The robot comes from MuJoCo Menagerie (``mujoco_menagerie``), entry
``scene_with_hands``. The model already contains Dex3-1 hands, so no hand is
attached (see NOTES.md). Modifications, all via ``mujoco.MjSpec``:

1. every ``<position>`` actuator becomes a torque motor (gain 1, no bias,
   ``ctrlrange = forcerange``), because the whole-body controller outputs torques;
2. the keyframe ``ctrl`` (position targets) is zeroed, since it would otherwise be read
   as torques, and the keyframe ``qpos`` is extended with the object's free joint;
3. a static table is added that collides only with the object;
4. a free-body object (box) and helper sites are added.

Bodies are added *after* the robot so that the pelvis stays body 1 (mink's
``ComTask`` hard-codes ``subtree_com[1]``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import mujoco_menagerie as mm
import numpy as np

from src.common.config import load_config

OBJECT_BODY = "object"
OBJECT_JOINT = "object_free"
OBJECT_GEOM = "object_geom"
OBJECT_SITE = "object_site"
TABLE_BODY = "table"


def _name(m: mujoco.MjModel, obj: mujoco.mjtObj, i: int) -> str:
    return mujoco.mj_id2name(m, obj, i) or ""


@dataclass
class ModelIndex:
    """Index maps into the compiled model."""

    nq_robot: int
    nv_robot: int
    obj_qadr: int
    obj_dadr: int
    act_dof: np.ndarray            # (nu,) dof address driven by each actuator
    act_joint_names: list[str]
    tau_max: np.ndarray            # (nu,) symmetric torque limits
    jnt_range_act: np.ndarray      # (nu, 2) joint ranges of actuated joints
    foot_body: dict[str, int]
    foot_geoms: dict[str, list[int]]
    foot_site: dict[str, int]
    pelvis: int
    torso: int
    palm_body: dict[str, int]
    grasp_site: dict[str, int]
    object_body: int
    object_geom: int
    object_site: int
    table_geom: int
    finger_act: dict[str, list[int]] = field(default_factory=dict)
    arm_act: dict[str, list[int]] = field(default_factory=dict)
    leg_act: list[int] = field(default_factory=list)
    waist_act: list[int] = field(default_factory=list)


@dataclass
class Built:
    model: mujoco.MjModel
    spec: mujoco.MjSpec
    idx: ModelIndex
    cfg: dict[str, Any]


def _convert_actuators_to_torque(spec: mujoco.MjSpec) -> None:
    for act in spec.actuators:
        lo, hi = float(act.forcerange[0]), float(act.forcerange[1])
        if not hi > lo:
            raise ValueError(f"actuator {act.name} has no forcerange; cannot set torque limits")
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.gainprm = np.zeros_like(np.asarray(act.gainprm))
        act.gainprm[0] = 1.0
        act.biastype = mujoco.mjtBias.mjBIAS_NONE
        act.biasprm = np.zeros_like(np.asarray(act.biasprm))
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.inheritrange = 0.0
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = np.array([lo, hi])
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = np.array([lo, hi])
        act.gear = np.array([1.0, 0, 0, 0, 0, 0])


def _add_table(spec: mujoco.MjSpec, tcfg: dict, bits: dict) -> None:
    cx, cy = tcfg["center_xy"]
    hz = tcfg["half_thickness"]
    top = tcfg["top_height"]
    hx, hy = tcfg["half_size_xy"]
    body = spec.worldbody.add_body(name=TABLE_BODY, pos=[cx, cy, top - hz])
    body.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, hz],
        rgba=tcfg["rgba"],
        contype=bits["table"],
        conaffinity=bits["table"],
    )
    # Visual-only legs: no collision with anything.
    leg_h = (top - 2 * hz) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.015, 0.015, leg_h],
                pos=[sx * (hx - 0.03), sy * (hy - 0.03), -hz - leg_h],
                rgba=tcfg["rgba"],
                contype=0,
                conaffinity=0,
            )


def _add_object(spec: mujoco.MjSpec, ocfg: dict, tcfg: dict, bits: dict) -> None:
    hs = np.asarray(ocfg["half_size"], dtype=float)
    cx, cy = tcfg["center_xy"]
    z = tcfg["top_height"] + hs[2]
    body = spec.worldbody.add_body(name=OBJECT_BODY, pos=[cx - 0.1, cy, z])
    body.add_freejoint(name=OBJECT_JOINT)
    if ocfg["shape"] != "box":
        raise ValueError("only box objects are implemented")
    body.add_geom(
        name=OBJECT_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=hs,
        mass=float(ocfg["mass"]),
        friction=ocfg["friction"],
        condim=int(ocfg["condim"]),
        rgba=ocfg["rgba"],
        contype=bits["object"],
        conaffinity=bits["object"],
    )
    body.add_site(name=OBJECT_SITE, size=[0.005, 0.005, 0.005], rgba=[0, 1, 0, 1], group=5)


def _add_grasp_sites(spec: mujoco.MjSpec, gcfg: dict) -> None:
    for side in ("left", "right"):
        b = spec.body(f"{side}_wrist_yaw_link")
        pos = np.array(gcfg["local_pos"], dtype=float)
        if side == "left":
            pos[1] = -pos[1]  # mirror the opposition axis
        b.add_site(name=f"{side}_grasp_site", pos=pos, size=[0.006, 0.006, 0.006], rgba=[0, 0, 1, 1], group=5)


def _fix_keyframes(spec: mujoco.MjSpec, nq_robot: int, obj_pos: np.ndarray) -> None:
    for key in spec.keys:
        q = np.asarray(key.qpos, dtype=float)
        if q.size == nq_robot:
            key.qpos = np.concatenate([q, obj_pos, [1.0, 0.0, 0.0, 0.0]])
        # ctrl were position targets; as torques they would be wrong.
        if np.asarray(key.ctrl).size:
            key.ctrl = np.zeros_like(np.asarray(key.ctrl, dtype=float))


def build_spec(cfg: dict | None = None) -> tuple[mujoco.MjSpec, dict]:
    cfg = cfg if cfg is not None else load_config(("model",))
    mcfg = cfg["model"]
    rcfg = mcfg["robot"]
    spec = mm.get(rcfg["menagerie_name"]).spec(rcfg["entry"])
    nq_robot = spec.compile().nq  # robot only (before adding the object)

    if mcfg["actuators"]["mode"] == "torque":
        _convert_actuators_to_torque(spec)
    else:
        raise ValueError("only torque actuators are supported")

    bits = mcfg["collision_bits"]
    _add_table(spec, mcfg["table"], bits)
    _add_object(spec, mcfg["object"], mcfg["table"], bits)
    _add_grasp_sites(spec, mcfg["grasp_site"])

    tc = mcfg["table"]
    obj_pos = np.array([tc["center_xy"][0] - 0.1, tc["center_xy"][1], tc["top_height"] + mcfg["object"]["half_size"][2]])
    _fix_keyframes(spec, nq_robot, obj_pos)

    spec.visual.global_.offwidth = int(mcfg["render"]["offwidth"])
    spec.visual.global_.offheight = int(mcfg["render"]["offheight"])
    return spec, cfg


def _index(m: mujoco.MjModel) -> ModelIndex:
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)

    oj = jid(OBJECT_JOINT)
    obj_qadr, obj_dadr = int(m.jnt_qposadr[oj]), int(m.jnt_dofadr[oj])

    act_jnt = m.actuator_trnid[:, 0]
    act_dof = np.array([m.jnt_dofadr[j] for j in act_jnt], dtype=int)
    act_names = [_name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in act_jnt]
    tau_max = m.actuator_ctrlrange[:, 1].copy()
    jr = np.array([m.jnt_range[j] for j in act_jnt])

    foot_body, foot_geoms, foot_site = {}, {}, {}
    for side in ("left", "right"):
        site = sid(f"{side}_foot")
        foot_site[side] = site
        b = int(m.site_bodyid[site])
        foot_body[side] = b
        foot_geoms[side] = [
            g for g in range(m.ngeom)
            if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g]
        ]

    def acts(pred):
        return [i for i, n in enumerate(act_names) if pred(n)]

    finger = {s: acts(lambda n, s=s: n.startswith(f"{s}_hand_")) for s in ("left", "right")}
    arm = {
        s: acts(lambda n, s=s: n.startswith(f"{s}_") and any(k in n for k in ("shoulder", "elbow", "wrist")))
        for s in ("left", "right")
    }
    legs = acts(lambda n: any(k in n for k in ("hip", "knee", "ankle")))
    waist = acts(lambda n: n.startswith("waist"))

    return ModelIndex(
        nq_robot=obj_qadr,
        nv_robot=obj_dadr,
        obj_qadr=obj_qadr,
        obj_dadr=obj_dadr,
        act_dof=act_dof,
        act_joint_names=act_names,
        tau_max=tau_max,
        jnt_range_act=jr,
        foot_body=foot_body,
        foot_geoms=foot_geoms,
        foot_site=foot_site,
        pelvis=bid("pelvis"),
        torso=bid("torso_link"),
        palm_body={s: bid(f"{s}_wrist_yaw_link") for s in ("left", "right")},
        grasp_site={s: sid(f"{s}_grasp_site") for s in ("left", "right")},
        object_body=bid(OBJECT_BODY),
        object_geom=gid(OBJECT_GEOM),
        object_site=sid(OBJECT_SITE),
        table_geom=gid("table_top"),
        finger_act=finger,
        arm_act=arm,
        leg_act=legs,
        waist_act=waist,
    )


def build_model(cfg: dict | None = None, object_mass: float | None = None) -> Built:
    """Compile the full scene. ``object_mass`` overrides the config value."""
    cfg = cfg if cfg is not None else load_config()
    if object_mass is not None:
        cfg = {**cfg, "model": {**cfg["model"], "object": {**cfg["model"]["object"], "mass": float(object_mass)}}}
    spec, cfg = build_spec(cfg)
    model = spec.compile()
    idx = _index(model)
    return Built(model=model, spec=spec, idx=idx, cfg=cfg)


def reset_to_stand(b: Built, data: mujoco.MjData) -> None:
    key = mujoco.mj_name2id(b.model, mujoco.mjtObj.mjOBJ_KEY, b.cfg["model"]["robot"]["keyframe"])
    mujoco.mj_resetDataKeyframe(b.model, data, key)
    mujoco.mj_forward(b.model, data)
