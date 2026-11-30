"""M2: unit checks of the whole-body QP at the nominal hold state."""
import mujoco
import numpy as np
import pytest

from src.common.config import load_config
from src.control.wbc import external_contact_wrench
from src.sim.episode import Episode


@pytest.fixture(scope="module")
def settled():
    ep = Episode(load_config())
    ep.reset()
    for _ in range(int(1.0 / ep.m.opt.timestep)):  # weld released at 0.4 s, settle
        ep.step()
    return ep


def _qp_once(ep):
    m, d = ep.m, ep.d
    mujoco.mj_step1(m, d)
    mujoco.mj_subtreeVel(m, d)
    tau_f = np.zeros(m.nu)
    tau_f[ep.grasp.act] = ep.grasp.torques(d, ep.t)
    out = ep.wbc.compute(d, ep.refs(None), tau_f[ep.wbc.fing_act], ep.tau_ext, ep.f_ext)
    return out


def test_qp_solves_and_respects_constraints(settled):
    ep = settled
    out = _qp_once(ep)
    w = ep.wbc
    assert out.ok
    f = out.forces
    tol = 1e-4
    assert np.all(f[:, 2] >= ep.cfg["wbc"]["fz_min"] - tol)
    assert np.all(np.abs(f[:, 0]) <= w.mu * f[:, 2] + tol)
    assert np.all(np.abs(f[:, 1]) <= w.mu * f[:, 2] + tol)
    ba = w.body_act
    assert np.all(np.abs(out.tau_cmd[ba]) <= ep.i.tau_max[ba] + 1e-6)
    # total vertical contact force supports robot + object weight (quasi-static)
    total = (w.mass + ep.obj_mass) * 9.81
    assert f[:, 2].sum() == pytest.approx(total, rel=0.05)


def test_floating_base_and_foot_equalities(settled):
    ep = settled
    out = _qp_once(ep)
    m, d, w = ep.m, ep.d, ep.wbc
    nv = w.nv
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    h = d.qfrc_bias[:nv] - d.qfrc_passive[:nv]
    Jc = np.zeros((w.nf, nv))
    jp = np.zeros((3, m.nv))
    for k, (g, bd) in enumerate(zip(w.cp_geoms, w.cp_body)):
        p = d.geom_xpos[g].copy()
        p[2] -= m.geom_size[g, 0]
        mujoco.mj_jac(m, d, jp, None, p, bd)
        Jc[3 * k: 3 * k + 3] = jp[:, :nv]
    res = M[:6, :nv] @ out.qacc + h[:6] - Jc[:, :6].T @ out.forces.reshape(-1) - ep.tau_ext[:6]
    assert np.max(np.abs(res)) < 1e-3 * w.mass * 9.81


def test_object_wrench_sign(settled):
    """With the object held still, the contact force on the robot is ~ the object's weight, downward."""
    ep = settled
    tau_ext, f_ext, counts = external_contact_wrench(ep.b, ep.d)
    assert counts["object"] > 0
    assert f_ext[2] == pytest.approx(-ep.obj_mass * 9.81, rel=0.15)
