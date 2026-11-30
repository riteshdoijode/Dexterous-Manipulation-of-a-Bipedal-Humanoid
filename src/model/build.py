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
    grasp_weld: int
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


def _add_grasp_site(spec: mujoco.MjSpec, side: str, local_pos) -> None:
    b = spec.body(f"{side}_wrist_yaw_link")
    b.add_site(name=f"{side}_grasp_site", pos=np.asarray(local_pos, float), size=[0.006, 0.006, 0.006],
               rgba=[0, 0, 1, 1], group=5)


GRASP_WELD = "grasp_weld"


def _add_grasp_weld(spec: mujoco.MjSpec, side: str, wcfg: dict) -> None:
    """Weld object -> palm, inactive by default.

    Used only (a) during grasp initialisation, while the fingers close, and (b)
    for the documented palm-weld sensitivity analysis. The relative pose
    (eq_data[3:10]) is set at run time from the current state.
    """
    spec.add_equality(
        name=GRASP_WELD,
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1=f"{side}_wrist_yaw_link",
        name2=OBJECT_BODY,
        active=False,
        solref=wcfg["solref"],
        # MjSpec's default weld data has anchor=(0,1,0); zero it explicitly.
        # Layout (mjNEQDATA=11 used, size 12): anchor(3), relpos(3), relquat(4), torquescale(1), unused.
        data=np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=float),
    )


def _attach_allegro(spec: mujoco.MjSpec, side: str, hcfg: dict) -> None:
    """Attach a Wonik Allegro hand (menagerie) to ``{side}_wrist_yaw_link`` via MjSpec.

    The Allegro palm body frame is used as the mount frame directly (its own world pose in
    the menagerie file is reset to identity), so ``mount_quat`` maps palm-local axes to
    the wrist frame: palm-local z (finger direction) -> wrist x, palm-local +x (palm
    face) -> wrist +y (medial), palm-local y -> wrist z.
    """
    wrist = spec.body(f"{side}_wrist_yaw_link")
    # remove the G1 "rubber hand" visual mesh that the Allegro replaces
    for g in list(wrist.geoms):
        if g.meshname == hcfg["remove_geom_mesh"]:
            spec.delete(g)
    hand = mm.get(hcfg["menagerie_name"]).spec(hcfg["model_entry"])
    palm = hand.body(hcfg["root_body"])
    palm.pos = np.zeros(3)
    palm.quat = np.array([1.0, 0.0, 0.0, 0.0])
    arm = hcfg.get("joint_armature")
    if arm is not None:
        for j in hand.joints:
            j.armature = float(arm)
    tau = float(hcfg["torque_limit"])
    for act in hand.actuators:
        act.forcerange = np.array([-tau, tau])
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    frame = wrist.add_frame(pos=hcfg["mount_pos"], quat=hcfg["mount_quat"])
    frame.attach_body(palm, hcfg["prefix"], "")


def _stand_qpos_by_name(base_model: mujoco.MjModel, key_qpos: np.ndarray, model: mujoco.MjModel,
                        obj_pos: np.ndarray) -> np.ndarray:
    """Map the menagerie 'stand' keyframe onto the final model by joint name."""
    q = model.qpos0.copy()
    for j in range(base_model.njnt):
        name = mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_JOINT, j)
        jt = base_model.jnt_type[j]
        n = 7 if jt == mujoco.mjtJoint.mjJNT_FREE else 4 if jt == mujoco.mjtJoint.mjJNT_BALL else 1
        a0 = base_model.jnt_qposadr[j]
        j2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j2 < 0:
            raise ValueError(f"joint {name} missing in final model")
        q[model.jnt_qposadr[j2]: model.jnt_qposadr[j2] + n] = key_qpos[a0: a0 + n]
    oj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, OBJECT_JOINT)
    a = model.jnt_qposadr[oj]
    q[a: a + 3] = obj_pos
    q[a + 3: a + 7] = [1.0, 0.0, 0.0, 0.0]
    return q


def build_spec(cfg: dict | None = None) -> tuple[mujoco.MjSpec, dict]:
    cfg = cfg if cfg is not None else load_config(("model",))
    mcfg = cfg["model"]
    rcfg = mcfg["robot"]
    hand_type = rcfg["hand"]
    hcfg = mcfg["hands"][hand_type]
    side = rcfg["manip_hand"]
    if "object_half_size" in hcfg:  # object sized for the hand
        mcfg = {**mcfg, "object": {**mcfg["object"], "half_size": list(hcfg["object_half_size"])}}
        cfg = {**cfg, "model": mcfg}
    spec = mm.get(rcfg["menagerie_name"]).spec(hcfg["entry"])

    # the menagerie keyframe, read before any modification (re-mapped by joint name below)
    base_model = spec.compile()
    kid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_KEY, rcfg["keyframe"])
    key_qpos = base_model.key_qpos[kid].copy()
    for key in list(spec.keys):
        spec.delete(key)

    # options first, so attach does not report a conflict
    for k, v in hcfg.get("sim_options", {}).items():
        if k == "cone":
            spec.option.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[v]
        else:
            setattr(spec.option, k, v)

    if hand_type == "allegro":
        _attach_allegro(spec, side, hcfg)
    elif hand_type != "dex3":
        raise ValueError(f"unknown hand {hand_type}")

    if mcfg["actuators"]["mode"] == "torque":
        _convert_actuators_to_torque(spec)
    else:
        raise ValueError("only torque actuators are supported")

    bits = mcfg["collision_bits"]
    _add_table(spec, mcfg["table"], bits)
    _add_object(spec, mcfg["object"], mcfg["table"], bits)
    _add_grasp_site(spec, side, hcfg["grasp_site_local_pos"])
    _add_grasp_weld(spec, side, mcfg["grasp_weld"])

    spec.visual.global_.offwidth = int(mcfg["render"]["offwidth"])
    spec.visual.global_.offheight = int(mcfg["render"]["offheight"])

    tc = mcfg["table"]
    obj_pos = np.array([tc["center_xy"][0] - 0.1, tc["center_xy"][1], tc["top_height"] + mcfg["object"]["half_size"][2]])
    model = spec.compile()
    q_stand = _stand_qpos_by_name(base_model, key_qpos, model, obj_pos)
    spec.add_key(name=rcfg["keyframe"], qpos=q_stand, ctrl=np.zeros(model.nu))
    return spec, cfg


def _index(m: mujoco.MjModel, cfg: dict) -> ModelIndex:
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

    rcfg = cfg["model"]["robot"]
    side = rcfg["manip_hand"]
    if rcfg["hand"] == "allegro":
        prefix = cfg["model"]["hands"]["allegro"]["prefix"]
        finger = {s: (acts(lambda n: n.startswith(prefix)) if s == side else []) for s in ("left", "right")}
    else:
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
        grasp_site={side: sid(f"{side}_grasp_site")},
        object_body=bid(OBJECT_BODY),
        object_geom=gid(OBJECT_GEOM),
        object_site=sid(OBJECT_SITE),
        table_geom=gid("table_top"),
        grasp_weld=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, GRASP_WELD),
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
    idx = _index(model, cfg)
    return Built(model=model, spec=spec, idx=idx, cfg=cfg)


def reset_to_stand(b: Built, data: mujoco.MjData) -> None:
    key = mujoco.mj_name2id(b.model, mujoco.mjtObj.mjOBJ_KEY, b.cfg["model"]["robot"]["keyframe"])
    mujoco.mj_resetDataKeyframe(b.model, data, key)
    mujoco.mj_forward(b.model, data)
