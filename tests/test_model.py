"""M1: model assembly tests (G1 + hand + table + object), for both supported hands."""
import mujoco
import numpy as np
import pytest

from src.common.config import load_config
from src.model.build import build_model, reset_to_stand

# robot dofs (excluding the 6 floating-base dofs): G1 29 + hand joints
EXPECTED = {"dex3": {"nu": 43, "fingers": (7, 7)}, "allegro": {"nu": 29 + 16, "fingers": (0, 16)}}


def _cfg(hand):
    cfg = load_config()
    cfg["model"]["robot"]["hand"] = hand
    return cfg


@pytest.fixture(scope="module", params=["dex3", "allegro"])
def built(request):
    return build_model(_cfg(request.param))


def test_compiles_with_expected_dims(built):
    m, i = built.model, built.idx
    e = EXPECTED[built.cfg["model"]["robot"]["hand"]]
    assert m.nu == e["nu"]
    assert i.nq_robot == 7 + e["nu"] and i.nv_robot == 6 + e["nu"]
    assert m.nq == i.nq_robot + 7 and m.nv == i.nv_robot + 6
    assert (len(i.finger_act["left"]), len(i.finger_act["right"])) == e["fingers"]


def test_pelvis_is_body_1(built):
    # mink.ComTask hard-codes subtree_com[1]; the robot must be body 1.
    assert mujoco.mj_id2name(built.model, mujoco.mjtObj.mjOBJ_BODY, 1) == "pelvis"
    assert built.model.body_rootid[built.idx.object_body] == built.idx.object_body


def test_actuators_are_torque_motors(built):
    m = built.model
    assert np.all(m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
    assert np.allclose(m.actuator_gainprm[:, 0], 1.0)
    assert np.all(m.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE)
    assert np.all(m.actuator_ctrllimited == 1) and np.all(m.actuator_forcelimited == 1)
    assert np.allclose(m.actuator_ctrlrange, m.actuator_forcerange)
    assert np.allclose(m.actuator_ctrlrange[:, 1], -m.actuator_ctrlrange[:, 0])
    assert m.actuator_ctrlrange[:, 1].min() > 0


def test_hand_joints_limited(built):
    m = built.model
    for a in built.idx.finger_act["right"]:
        assert m.jnt_limited[m.actuator_trnid[a, 0]]


def test_keyframe_has_zero_ctrl_and_object(built):
    d = mujoco.MjData(built.model)
    reset_to_stand(built, d)
    assert np.allclose(d.ctrl, 0.0)
    assert d.qpos[2] == pytest.approx(0.79, abs=1e-6)
    q = d.qpos[built.idx.obj_qadr + 3: built.idx.obj_qadr + 7]
    assert np.linalg.norm(q) == pytest.approx(1.0)


def _collides(m, g1, g2):
    return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))


def test_collision_filtering(built):
    m, i = built.model, built.idx
    robot_geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == i.pelvis and m.geom_contype[g]]
    assert len(robot_geoms) > 0
    assert not any(_collides(m, g, i.table_geom) for g in robot_geoms)
    hand_bodies = {int(m.jnt_bodyid[m.actuator_trnid[a, 0]]) for a in i.finger_act["right"]}
    hand_geoms = [g for g in robot_geoms if m.geom_bodyid[g] in hand_bodies]
    assert hand_geoms and all(_collides(m, g, i.object_geom) for g in hand_geoms)
    assert _collides(m, i.object_geom, i.table_geom)


def test_object_rests_on_table(built):
    """Object dropped onto the table stays on it (robot held kinematically)."""
    m, i = built.model, built.idx
    d = mujoco.MjData(m)
    reset_to_stand(built, d)
    q_robot = d.qpos[: i.nq_robot].copy()
    z0 = d.qpos[i.obj_qadr + 2]
    for _ in range(250):  # 0.5 s
        d.qpos[: i.nq_robot] = q_robot
        d.qvel[: i.nv_robot] = 0.0
        mujoco.mj_step(m, d)
    assert abs(d.qpos[i.obj_qadr + 2] - z0) < 2e-3


def test_object_mass_override():
    b = build_model(load_config(), object_mass=1.25)
    assert b.model.body_mass[b.idx.object_body] == pytest.approx(1.25)
