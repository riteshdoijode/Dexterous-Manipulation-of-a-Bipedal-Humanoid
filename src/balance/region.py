"""COM position-velocity balance regions from whole-body simulation (no reduced-order model).

For a load condition and an axis (sagittal x / lateral y), a trial starts from a whole-body
state whose robot+object CoM is offset by ``delta`` from its nominal (support centre) and
moves with velocity ``v`` along the axis (feet flat and still, hand at its reference pose),
then runs the whole-body QP controller with nominal references for ``horizon_s``.
Recoverable = no failure event (configs/region.yaml) and CoM at rest near nominal at the end.

The region is controller-specific: it is the set of states this controller recovers from
with fixed contacts (an inner approximation of the true balance region; cf. Mummolo et al.
2018, who compute controller-independent boundaries by optimisation).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import mujoco
import numpy as np

from src.balance.init_state import com_velocity_qdot, stance_ik
from src.sched.margin import RegionBoundary
from src.sim.episode import Episode

AXIS_VEC = {"sagittal": np.array([1.0, 0.0]), "lateral": np.array([0.0, 1.0])}


@dataclass
class Load:
    """A load condition. object_mass None = no object (no-load)."""
    name: str
    object_mass: float | None = None
    hold_pos: list | None = None
    grasp_mode: str = "contact"
    manip: dict | None = None          # {"s": speed scale, "p0": start phase} -> hand follows the task
    arm: str = "hold"                  # "hold" (hand task at the hold pose) or "neutral" (no-load posture)

    def key(self) -> str:
        return f"{self.name}|{self.object_mass}|{self.hold_pos}|{self.grasp_mode}|{self.manip}|{self.arm}"


@dataclass
class TrialResult:
    delta: float
    v: float
    recoverable: bool
    reason: str
    t_end: float
    final_com_err: float = np.nan
    final_com_vel: float = np.nan
    dropped: bool = False
    peak_hand_acc: float = 0.0
    extra: dict = field(default_factory=dict)


class RegionRunner:
    def __init__(self, cfg: dict, load: Load):
        self.cfg = cfg
        self.load = load
        self.rcfg = cfg["region"]
        with_obj = load.object_mass is not None
        self.ep = Episode(cfg, object_mass=load.object_mass if with_obj else None, with_object=with_obj,
                          grasp_mode=load.grasp_mode, hold_pos=load.hold_pos, arm_mode=load.arm)
        self.snapshot = self.ep.settle_snapshot(1.0)
        self.obj_mass = self.ep.obj_mass if with_obj else 0.0
        m = self.ep.m
        # posture regularisation: COM offsets are realised mainly by the legs (ankle/hip lean)
        cost = np.full(m.nv, 5.0)
        cost[:6] = 0.0
        # Initial states: the body leans through the legs; both arms stay at their nominal
        # configuration relative to the torso (same posture family in every load condition).
        for a in self.ep.i.leg_act:
            cost[self.ep.i.act_dof[a]] = 0.05
        cost[self.ep.i.nv_robot:] = 0.0
        self.posture_cost = cost
        self.c_nom = np.array([*self.ep.c_des_xy])
        T_nom = float(cfg["task"]["reorient"].get("T_nom_s", 1.0))
        self.T_nom = T_nom

    # -------------------------------------------------------------- initial state
    def hand_ref_at(self, t: float):
        """Task reference at time t, in the nominal frame (Episode maps it to the current pelvis frame)."""
        if self.load.arm == "neutral":
            return None, None
        man = self.load.manip
        if man is None:
            return self.ep.traj.ref(0.0), None
        pdot = man["s"] / self.T_nom
        p = man["p0"] + pdot * t
        if p >= 1.0:
            return self.ep.traj.ref(1.0), 1.0
        return self.ep.traj.ref(p, pdot), p

    def _ik_at(self, axis: str, delta: float, q_init: np.ndarray) -> tuple[np.ndarray, dict]:
        """Whole-body configuration whose robot+object CoM is at nominal + delta * axis."""
        ep, i = self.ep, self.ep.i
        target_tot = self.c_nom + delta * AXIS_VEC[axis]
        hand_targets = None  # arm fixed relative to the torso via the posture cost
        robot_target = target_tot.copy()
        q, info = q_init.copy(), {}
        for _ in range(3):  # fixed point: robot CoM target so that robot+object CoM hits the target
            q, info = stance_ik(ep.b, robot_target, self.cfg["task"]["stance"]["pelvis_height"],
                                hand_targets=hand_targets, q_init=q, posture_q=ep.q_nom,
                                foot_ref=ep.fr, iters=300, tol=1e-7, posture_cost=self.posture_cost)
            if self.obj_mass == 0.0:
                break
            tot = self._total_com_xy(q)
            robot_target = robot_target + (target_tot - tot)
        return q, info

    def _total_com_xy(self, q: np.ndarray) -> np.ndarray:
        ep, i = self.ep, self.ep.i
        d = mujoco.MjData(ep.m)
        d.qpos[:] = q
        mujoco.mj_kinematics(ep.m, d)
        mujoco.mj_comPos(ep.m, d)
        cr = d.subtree_com[i.pelvis][:2]
        if self.obj_mass == 0.0:
            return cr.copy()
        P = i.palm_body[ep.side]
        obj = d.xpos[P] + d.xmat[P].reshape(3, 3) @ self.snapshot["obj_rel_pos"]
        return (ep.robot_mass * cr + self.obj_mass * obj[:2]) / (ep.robot_mass + self.obj_mass)

    def initial_state(self, axis: str, delta: float, v: float) -> tuple[np.ndarray, np.ndarray, dict]:
        """Configuration from IK at delta; velocity along the same IK posture family
        (finite-difference tangent dq/d delta scaled to CoM velocity v), then minimally
        corrected (mass metric) so that feet are still, the robot+object CoM moves at v,
        and the hand moves with its reference twist."""
        ep, i = self.ep, self.ep.i
        q, info = self._ik_at(axis, delta, ep.q_nom)
        d = mujoco.MjData(ep.m)
        d.qpos[:] = q
        mujoco.mj_forward(ep.m, d)
        if self.obj_mass > 0:
            P = i.palm_body[ep.side]
            d.qpos[i.obj_qadr: i.obj_qadr + 3] = d.xpos[P] + d.xmat[P].reshape(3, 3) @ self.snapshot["obj_rel_pos"]
            mujoco.mj_forward(ep.m, d)
        qd_prior = None
        if v != 0.0:
            eps = 0.005
            q2, _ = self._ik_at(axis, delta + eps, q)
            tang = np.zeros(ep.m.nv)
            mujoco.mj_differentiatePos(ep.m, tang, eps, q, q2)
            qd_prior = tang * v
        href, _ = self.hand_ref_at(0.0)
        hand = None
        if href is not None and self.load.manip is not None:
            # hand twist = body-induced twist (posture-family tangent) + task twist at p0
            gs = i.grasp_site[ep.side]
            jp, jr = np.zeros((3, ep.m.nv)), np.zeros((3, ep.m.nv))
            mujoco.mj_jacSite(ep.m, d, jp, jr, gs)
            body_tw = np.concatenate([jp, jr]) @ (qd_prior if qd_prior is not None else np.zeros(ep.m.nv))
            hand = (gs, body_tw + np.concatenate([href.vel, href.angvel]))
        vel = np.zeros(3)
        vel[:2] = v * AXIS_VEC[axis]
        qd = com_velocity_qdot(ep.b, d, vel, object_mass=self.obj_mass, hand=hand, qd_prior=qd_prior)
        info["hand_err_ik"] = info["hand_err"][0] if info.get("hand_err") else 0.0
        tol = self.rcfg["ik_tol"]
        # CoM error of the realised robot+object CoM (not only the robot CoM IK task)
        info["total_com_err"] = float(np.linalg.norm(self._total_com_xy(q) - (self.c_nom + delta * AXIS_VEC[axis])))
        info["ik_feasible"] = bool(info["foot_err"] <= tol["foot_err"] and info["total_com_err"] <= tol["com_err"]
                                   and info["pelvis_z_err"] <= tol["pelvis_z_err"] and info["hand_err_ik"] <= tol["hand_err"])
        return q, qd, info

    # -------------------------------------------------------------- trial
    def run(self, axis: str, delta: float, v: float, horizon: float | None = None) -> TrialResult:
        rc = self.rcfg
        T = rc["horizon_s"] if horizon is None else horizon
        fail = rc["failure"]
        q, qd, info = self.initial_state(axis, delta, v)
        if not info["ik_feasible"]:
            return TrialResult(delta=delta, v=v, recoverable=False, reason="ik_infeasible", t_end=0.0,
                               extra={"ik_hand_err": info["hand_err_ik"], "ik_info": {k: info[k] for k in
                                      ("foot_err", "total_com_err", "pelvis_z_err", "hand_err_ik")}})
        ep = self.ep
        ep.reset_state(q, qd)
        d, i = ep.d, ep.i
        dt = ep.m.opt.timestep
        n = int(round(T / dt))
        pz0 = float(d.xpos[i.pelvis][2])
        foot0 = {s: d.site_xpos[i.foot_site[s]].copy() for s in ("left", "right")}
        reason = "ok"
        peak_acc = 0.0
        t0 = ep.t
        for k in range(n):
            href, ph = self.hand_ref_at(ep.t - t0)
            if href is not None:
                peak_acc = max(peak_acc, float(np.linalg.norm(href.acc)))
            ep.step(hand=href, phase=(ph if self.load.manip is not None else None))
            L = ep.log
            if not L.qp_ok[-1] and len(L.qp_ok) and np.sum(~np.asarray(L.qp_ok)) > fail["qp_failures"]:
                reason = "qp_failure"
                break
            if k % 10 == 0 or k == n - 1:
                if d.xpos[i.pelvis][2] < pz0 - fail["pelvis_drop_m"] or L.tilt_deg[-1] > fail["tilt_deg"]:
                    reason = "fall"
                    break
                bad = None
                for j, s in enumerate(("left", "right")):
                    dp = d.site_xpos[i.foot_site[s]] - foot0[s]
                    if 1000 * np.linalg.norm(dp[:2]) > fail["foot_slip_mm"]:
                        bad = "foot_slip"
                    elif 1000 * abs(dp[2]) > fail["foot_rise_mm"] or L.foot_tilt_deg[-1][j] > fail["foot_tilt_deg"]:
                        bad = "foot_lift"
                if bad:
                    reason = bad
                    break
                if np.sum(L.body_limit_active) > fail["body_limit_activations"]:
                    reason = "joint_limit"
                    break
                if np.sum(L.nonfoot_floor) > fail["nonfoot_floor_contacts"]:
                    reason = "body_floor_contact"
                    break
        hv = np.asarray(ep.log.hand_vel)
        meas_acc = 0.0
        if len(hv) > 12:  # measured hand acceleration, 10-step (20 ms) finite difference
            meas_acc = float(np.max(np.linalg.norm(hv[10:] - hv[:-10], axis=1) / (10 * ep.m.opt.timestep)))
        res = TrialResult(delta=delta, v=v, recoverable=False, reason=reason, t_end=ep.t - t0, peak_hand_acc=peak_acc,
                          extra={"ik_hand_err": info.get("hand_err_ik", np.nan), "meas_hand_acc": meas_acc})
        ct = np.asarray(ep.log.com_total)
        res.dropped = bool(self.obj_mass > 0 and np.min(ep.log.obj_z) < 0.5)
        if reason == "ok":
            ce = float(np.linalg.norm(ct[-1, :2] - self.c_nom))
            k = min(10, len(ct) - 1)
            cv = float(np.linalg.norm((ct[-1, :2] - ct[-1 - k, :2]) / (k * dt)))
            res.final_com_err, res.final_com_vel = ce, cv
            if ce <= rc["rest"]["com_pos_tol"] and cv <= rc["rest"]["com_vel_tol"]:
                res.recoverable = True
            else:
                res.reason = "not_at_rest"
        return res


# ------------------------------------------------------------------ parallel helpers
_RUNNERS: dict = {}
_CFG: dict | None = None


def _worker_init(cfg: dict) -> None:
    global _CFG
    _CFG = cfg
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _runner(load: Load) -> RegionRunner:
    k = load.key()
    if k not in _RUNNERS:
        _RUNNERS.clear()  # loads are processed one at a time; keep memory bounded
        _RUNNERS[k] = RegionRunner(_CFG, load)
    return _RUNNERS[k]


def run_trial_job(args) -> dict:
    load, axis, delta, v, horizon = args
    r = _runner(load).run(axis, delta, v, horizon)
    return {"delta": r.delta, "v": r.v, "recoverable": r.recoverable, "reason": r.reason, "t_end": r.t_end,
            "final_com_err": r.final_com_err, "final_com_vel": r.final_com_vel, "dropped": r.dropped,
            "peak_hand_acc": r.peak_hand_acc, "ik_hand_err": r.extra.get("ik_hand_err"),
            "meas_hand_acc": r.extra.get("meas_hand_acc", 0.0)}


def support_geometry(ep: Episode, axis: str) -> tuple[float, float, float]:
    """(L, lo, hi): support half-length along the axis and polygon extents relative to the centre."""
    pts = ep.fr.contact_points[:, :2] - ep.fr.support_center[None, :]
    c = pts @ AXIS_VEC[axis]
    return float((c.max() - c.min()) / 2), float(c.min()), float(c.max())


def columns_from_grid(deltas: np.ndarray, vs: np.ndarray, rec: np.ndarray) -> tuple[list, dict]:
    """Per column: the largest contiguous recoverable block -> (i_lo, i_hi) indices (or None)."""
    cols, stats = [], {"contiguous": 0, "nonempty": 0, "truncated": 0}
    for k in range(len(deltas)):
        r = rec[k]
        idx = np.flatnonzero(r)
        if len(idx) == 0:
            cols.append(None)
            continue
        stats["nonempty"] += 1
        blocks = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        if len(blocks) == 1:
            stats["contiguous"] += 1
        b = max(blocks, key=len)
        if b[0] == 0 or b[-1] == len(vs) - 1:
            stats["truncated"] += 1
        cols.append((int(b[0]), int(b[-1])))
    return cols, stats


def lip_region(L: float, lo: float, hi: float, omega: float, deltas: np.ndarray) -> RegionBoundary:
    """Reference only: LIP capture point xi = delta + v/omega inside [lo, hi] (support extents)."""
    return RegionBoundary("lip", deltas.copy(), (lo - deltas) * omega, (hi - deltas) * omega, L, omega)


def iou(a: RegionBoundary, b: RegionBoundary, xlim, ylim, n: int = 300) -> float:
    """Intersection-over-union of two regions on a raster over the grid bounds (physical units)."""
    X, Y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    pa = a.contains(X.ravel(), Y.ravel())
    pb = b.contains(X.ravel(), Y.ravel())
    u = np.sum(pa | pb)
    return float(np.sum(pa & pb) / u) if u else float("nan")


# ------------------------------------------------------------------ region computation
def grid_values(rcfg: dict, axis: str, quick: bool) -> tuple[np.ndarray, np.ndarray, int, float]:
    a = rcfg["axes"][axis]
    lin = lambda lo, hi, n: np.round(np.linspace(lo, hi, n), 10) + 0.0  # exact 0.0, no -1e-16
    if quick:
        q = rcfg["quick"]
        return (lin(a["delta"]["min"], a["delta"]["max"], q["delta_n"]),
                lin(a["v"]["min"], a["v"]["max"], q["v_n"]), q["bisection_iters"], q["horizon_s"])
    return (lin(a["delta"]["min"], a["delta"]["max"], a["delta"]["n"]),
            lin(a["v"]["min"], a["v"]["max"], a["v"]["n"]), rcfg["bisection_iters"], rcfg["horizon_s"])


def compute_region(pool, cfg: dict, load: Load, axis: str, quick: bool = False, L_omega: tuple | None = None) -> dict:
    """Coarse grid + per-column edge bisection. Edges are the recoverable end of each final
    bracket (conservative inner estimate). Returns a JSON-serialisable dict."""
    deltas, vs, n_bis, horizon = grid_values(cfg["region"], axis, quick)
    jobs = [(load, axis, float(dl), float(v), horizon) for dl in deltas for v in vs]
    rows = pool.map(run_trial_job, jobs)
    rec = np.array([r["recoverable"] for r in rows]).reshape(len(deltas), len(vs))
    cols, stats = columns_from_grid(deltas, vs, rec)
    v_lo = np.full(len(deltas), np.nan)
    v_hi = np.full(len(deltas), np.nan)
    brackets = []  # [k, side, v_rec, v_unrec]
    for k, c in enumerate(cols):
        if c is None:
            continue
        i0, i1 = c
        v_lo[k], v_hi[k] = vs[i0], vs[i1]
        if i1 < len(vs) - 1:
            brackets.append([k, "hi", vs[i1], vs[i1 + 1]])
        if i0 > 0:
            brackets.append([k, "lo", vs[i0], vs[i0 - 1]])
    refine_rows = []
    for _ in range(n_bis):
        if not brackets:
            break
        mids = [0.5 * (b[2] + b[3]) for b in brackets]
        res = pool.map(run_trial_job, [(load, axis, float(deltas[b[0]]), float(mv), horizon) for b, mv in zip(brackets, mids)])
        refine_rows += res
        for b, mv, r in zip(brackets, mids, res):
            if r["recoverable"]:
                b[2] = mv
            else:
                b[3] = mv
    for k, side, v_rec, _ in brackets:
        if side == "hi":
            v_hi[k] = v_rec
        else:
            v_lo[k] = v_rec
    out = {
        "load": load.__dict__, "axis": axis, "quick": quick, "horizon_s": horizon,
        "grid": {"delta": deltas.tolist(), "v": vs.tolist(), "recoverable": rec.astype(int).tolist(),
                 "reason": [[r["reason"] for r in rows[k * len(vs):(k + 1) * len(vs)]] for k in range(len(deltas))],
                 "dropped": [[bool(r["dropped"]) for r in rows[k * len(vs):(k + 1) * len(vs)]] for k in range(len(deltas))],
                 "peak_hand_acc": float(max(r["peak_hand_acc"] for r in rows)),
                 "meas_hand_acc_median": _pct([r["meas_hand_acc"] for r in rows if r["reason"] != "ik_infeasible"], 50),
                 "meas_hand_acc_p95": _pct([r["meas_hand_acc"] for r in rows if r["reason"] != "ik_infeasible"], 95)},
        "column_stats": stats,
        "n_trials": len(rows) + len(refine_rows),
        "boundary_raw": {"delta": deltas.tolist(), "v_lo": [None if not np.isfinite(x) else float(x) for x in v_lo],
                         "v_hi": [None if not np.isfinite(x) else float(x) for x in v_hi]},
    }
    return out


def _pct(x, q):
    x = [v for v in x if v is not None]
    return float(np.percentile(x, q)) if x else None


def boundary_from_result(res: dict, L: float, omega: float) -> RegionBoundary:
    br = res["boundary_raw"]
    f = lambda a: np.array([np.nan if x is None else x for x in a], float)
    return RegionBoundary(res["axis"], np.asarray(br["delta"], float), f(br["v_lo"]), f(br["v_hi"]), L, omega)


def monotone_bins(res: dict) -> tuple[bool, list]:
    """Recoverable fraction per |v| level (coarse grid, pooled over delta and sign)."""
    vs = np.asarray(res["grid"]["v"])
    rec = np.asarray(res["grid"]["recoverable"], float)
    levels = np.unique(np.round(np.abs(vs), 9))
    frac = [float(rec[:, np.isclose(np.abs(vs), lv)].mean()) for lv in levels]
    ok = all(frac[j + 1] <= frac[j] + 1e-12 for j in range(len(frac) - 1))
    return ok, list(zip(levels.tolist(), frac))


def mirror_symdiff(rb: RegionBoundary, n: int = 400) -> float:
    """|R xor mirror(R)| / |R| with mirror (delta, v) -> (-delta, -v), on a raster."""
    dmax = float(np.max(np.abs(rb.delta)))
    ok = np.isfinite(rb.v_hi)
    vmax = float(np.nanmax(np.abs(np.concatenate([rb.v_lo[ok], rb.v_hi[ok]])))) if ok.any() else 1.0
    X, Y = np.meshgrid(np.linspace(-dmax, dmax, n), np.linspace(-1.05 * vmax, 1.05 * vmax, n))
    a = rb.contains(X.ravel(), Y.ravel())
    b = rb.contains(-X.ravel(), -Y.ravel())
    return float(np.sum(a ^ b) / max(1, np.sum(a)))
