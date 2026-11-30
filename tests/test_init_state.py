"""M3: whole-body initial states realise the requested COM state with feet still."""
import mujoco
import numpy as np
import pytest

from src.balance.region import AXIS_VEC, Load, RegionRunner
from src.common.config import load_config


@pytest.fixture(scope="module", params=["noload", "object"])
def runner(request):
    cfg = load_config()
    load = Load("noload", arm="neutral") if request.param == "noload" else Load("m05", object_mass=0.5)
    return RegionRunner(cfg, load)


@pytest.mark.parametrize("axis,delta,v", [("sagittal", 0.05, 0.2), ("sagittal", -0.03, -0.25), ("lateral", 0.06, 0.2)])
def test_initial_state(runner, axis, delta, v):
    q, qd, info = runner.initial_state(axis, delta, v)
    assert info["ik_feasible"]
    ep = runner.ep
    ep.reset_state(q, qd)
    m, d, i = ep.m, ep.d, ep.i
    # feet at their reference poses (within 1 mm) and still
    for s in ("left", "right"):
        assert np.linalg.norm(d.site_xpos[i.foot_site[s]] - ep.fr.pos[s]) < 1e-3
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, i.foot_site[s])
        assert np.linalg.norm(jp @ d.qvel) < 1e-6 and np.linalg.norm(jr @ d.qvel) < 1e-6
    # robot+object CoM position within 1 mm, velocity within 1e-3 m/s
    mujoco.mj_subtreeVel(m, d)
    Mr, mo = ep.robot_mass, runner.obj_mass
    c = (Mr * d.subtree_com[i.pelvis] + mo * d.xpos[i.object_body]) / (Mr + mo) if mo else d.subtree_com[i.pelvis]
    cv = (Mr * d.subtree_linvel[i.pelvis] + mo * d.qvel[i.obj_dadr: i.obj_dadr + 3]) / (Mr + mo) if mo else d.subtree_linvel[i.pelvis]
    target = runner.c_nom + delta * AXIS_VEC[axis]
    assert np.linalg.norm(c[:2] - target) < 1e-3
    vt = np.zeros(2)
    vt[:] = v * AXIS_VEC[axis]
    assert np.linalg.norm(cv[:2] - vt) < 1e-3
