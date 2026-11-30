"""Region geometry and the signed, normalised balance margin.

A region along one horizontal axis is stored as columns: for each COM offset delta_k
(sorted), the recoverable COM velocities form an interval [v_lo_k, v_hi_k] (NaN if empty).
In normalised coordinates  x = delta / L,  y = v / (omega L)  the region is the polygon
traced by (x_k, y_hi_k) left->right and (x_k, y_lo_k) right->left over non-empty columns.

margin(state) = signed Euclidean distance of the normalised state to the region boundary
(positive inside), divided by the same quantity for the nominal state (0, 0) in the
reference (no-load) region of that axis:  m = 1 at nominal no-load, 0 on the boundary,
< 0 outside. Axes are combined conservatively with min(m_sag, m_lat) (decoupled-axes
assumption, stated as a limitation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RegionBoundary:
    axis: str
    delta: np.ndarray
    v_lo: np.ndarray
    v_hi: np.ndarray
    L: float
    omega: float

    def to_dict(self) -> dict:
        return {"axis": self.axis, "delta": self.delta.tolist(), "v_lo": _nan_list(self.v_lo),
                "v_hi": _nan_list(self.v_hi), "L": self.L, "omega": self.omega}

    @staticmethod
    def from_dict(d: dict) -> "RegionBoundary":
        f = lambda a: np.array([np.nan if x is None else x for x in a], float)
        return RegionBoundary(d["axis"], np.asarray(d["delta"], float), f(d["v_lo"]), f(d["v_hi"]), float(d["L"]), float(d["omega"]))

    def normalise(self, delta, v) -> np.ndarray:
        return np.stack([np.asarray(delta, float) / self.L, np.asarray(v, float) / (self.omega * self.L)], axis=-1)

    def polygon(self) -> np.ndarray:
        ok = np.isfinite(self.v_lo) & np.isfinite(self.v_hi)
        if ok.sum() == 0:
            return np.zeros((0, 2))
        d, lo, hi = self.delta[ok], self.v_lo[ok], self.v_hi[ok]
        upper = self.normalise(d, hi)
        lower = self.normalise(d[::-1], lo[::-1])
        return np.vstack([upper, lower])

    def area(self) -> float:
        """Normalised area (shoelace)."""
        P = self.polygon()
        if len(P) < 3:
            return 0.0
        x, y = P[:, 0], P[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def contains(self, delta, v) -> np.ndarray:
        return signed_distance(self.polygon(), self.normalise(delta, v)) > 0

    def signed_distance(self, delta, v) -> np.ndarray:
        return signed_distance(self.polygon(), self.normalise(delta, v))

    def extents(self) -> dict:
        """Velocity extents at delta = 0 and position extents at v = 0 (physical units), by interpolation."""
        ok = np.isfinite(self.v_lo)
        out = {"v_max_at_delta0": np.nan, "v_min_at_delta0": np.nan, "delta_max_at_v0": np.nan, "delta_min_at_v0": np.nan}
        if ok.sum() >= 2:
            out["v_max_at_delta0"] = float(np.interp(0.0, self.delta[ok], self.v_hi[ok], left=np.nan, right=np.nan))
            out["v_min_at_delta0"] = float(np.interp(0.0, self.delta[ok], self.v_lo[ok], left=np.nan, right=np.nan))
            inside0 = ok & (self.v_lo <= 0) & (self.v_hi >= 0)
            if inside0.any():
                out["delta_max_at_v0"] = float(self.delta[inside0].max())
                out["delta_min_at_v0"] = float(self.delta[inside0].min())
        return out


def _nan_list(a):
    return [None if not np.isfinite(x) else float(x) for x in a]


def _point_in_polygon(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x1, y1 = P[:, 0][None, :], P[:, 1][None, :]
    x2, y2 = np.roll(P[:, 0], -1)[None, :], np.roll(P[:, 1], -1)[None, :]
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    cross = cond & (x < xint)
    return (np.sum(cross, axis=1) % 2) == 1


def _dist_to_segments(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    A = P[None, :, :]
    B = np.roll(P, -1, axis=0)[None, :, :]
    X = pts[:, None, :]
    AB = B - A
    denom = np.sum(AB * AB, axis=2)
    denom = np.where(denom > 0, denom, 1.0)
    t = np.clip(np.sum((X - A) * AB, axis=2) / denom, 0.0, 1.0)
    proj = A + t[..., None] * AB
    return np.min(np.linalg.norm(X - proj, axis=2), axis=1)


def signed_distance(P: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float))
    if len(P) < 3:
        return np.full(len(pts), -np.inf)
    dist = _dist_to_segments(P, pts)
    inside = _point_in_polygon(P, pts)
    return np.where(inside, dist, -dist)


class Margin:
    """Signed normalised margin w.r.t. a region, scaled by the no-load nominal distance."""

    def __init__(self, region: RegionBoundary, reference: RegionBoundary):
        self.region = region
        d0 = float(reference.signed_distance(0.0, 0.0)[0])
        if not d0 > 0:
            raise ValueError("nominal state is not inside the reference region")
        self.d0 = d0

    def __call__(self, delta, v) -> np.ndarray:
        return self.region.signed_distance(delta, v) / self.d0


# ----------------------------------------------------------------------------- region lookup
def _intersect(a: RegionBoundary, b: RegionBoundary) -> RegionBoundary:
    """Column-wise intersection (same delta grid)."""
    if not np.allclose(a.delta, b.delta):
        raise ValueError("regions on different delta grids")
    lo = np.fmax(a.v_lo, b.v_lo)
    hi = np.fmin(a.v_hi, b.v_hi)
    bad = ~(np.isfinite(lo) & np.isfinite(hi)) | (lo > hi) | np.isnan(a.v_lo) | np.isnan(b.v_lo)
    lo, hi = lo.copy(), hi.copy()
    lo[bad] = np.nan
    hi[bad] = np.nan
    return RegionBoundary(a.axis, a.delta.copy(), lo, hi, a.L, a.omega)


class RegionLookup:
    """Balance regions R(s, p) measured in M4 (results/region_dynamic.json) and the static hold
    region after task completion (results/region_mass.json at the task object mass).

    - s between measured levels -> the next higher measured level (conservative: faster);
    - phase p between measured start phases p0_k <= p < p0_{k+1} -> intersection of R(s, p0_k)
      and R(s, p0_{k+1}) (conservative); p >= last p0 -> R(s, p0_last); p >= 1 -> static region.
    Normalisation: the no-load nominal signed distance per axis (results/region_noload.json).
    """

    def __init__(self, dynamic: dict, mass: dict, noload: dict, task_mass: float, axes=("sagittal", "lateral")):
        self.axes = list(axes)
        self.d0, self.geom = {}, {}
        for ax in self.axes:
            a = noload["axes"][ax]
            g = a["geometry"]
            self.geom[ax] = (g["L"], g["omega"])
            rb0 = _rb(a, *self.geom[ax])
            self.d0[ax] = float(rb0.signed_distance(0.0, 0.0)[0])
        byk = {}
        for s in dynamic["settings"]:
            if not s["feasible"]:
                continue
            k = (float(s["load"]["manip"]["s"]), float(s["load"]["manip"]["p0"]))
            byk[k] = {ax: _rb(s["regions"][ax], *self.geom[ax]) for ax in self.axes}
        self.s_levels = sorted({k[0] for k in byk})
        self.p_levels = sorted({k[1] for k in byk})
        self.static = None
        for s in mass["settings"]:
            if s["feasible"] and abs(float(s["level"]) - task_mass) < 1e-9:
                self.static = {ax: _rb(s["regions"][ax], *self.geom[ax]) for ax in self.axes}
        if self.static is None:
            raise ValueError("no static region at the task mass")
        # precompute segment regions
        self.seg = {}
        for sv in self.s_levels:
            for j, p0 in enumerate(self.p_levels):
                nxt = self.p_levels[j + 1] if j + 1 < len(self.p_levels) else None
                self.seg[(sv, j)] = {ax: (_intersect(byk[(sv, p0)][ax], byk[(sv, nxt)][ax]) if nxt is not None
                                          else byk[(sv, p0)][ax]) for ax in self.axes}

    def s_level(self, s: float) -> float:
        for sv in self.s_levels:
            if s <= sv + 1e-9:
                return sv
        return self.s_levels[-1]

    def regions(self, s: float, p: float) -> dict:
        if p >= 1.0:
            return self.static
        j = int(np.searchsorted(self.p_levels, p, side="right") - 1)
        j = max(0, min(j, len(self.p_levels) - 1))
        return self.seg[(self.s_level(s), j)]

    def margin(self, delta_xy: np.ndarray, v_xy: np.ndarray, s: float, p: float) -> float:
        R = self.regions(s, p)
        out = np.inf
        for k, ax in enumerate(self.axes):
            rb = R[ax]
            if len(rb.polygon()) < 3:
                return -10.0  # empty region: no recoverable state at all
            m = float(rb.signed_distance(delta_xy[k], v_xy[k])[0]) / self.d0[ax]
            out = min(out, m)
        return max(out, -10.0)


def _rb(res: dict, L: float, omega: float) -> RegionBoundary:
    br = res["boundary_raw"]
    f = lambda a: np.array([np.nan if x is None else x for x in a], float)
    return RegionBoundary(res["axis"], np.asarray(br["delta"], float), f(br["v_lo"]), f(br["v_hi"]), L, omega)


def com_state(ep) -> tuple[np.ndarray, np.ndarray]:
    """Robot+object CoM offset from its nominal (support centre) and velocity, horizontal."""
    d, i = ep.d, ep.i
    Mr, mo = ep.robot_mass, (ep.obj_mass if ep.with_object else 0.0)
    c = Mr * d.subtree_com[i.pelvis][:2]
    v = Mr * d.subtree_linvel[i.pelvis][:2]
    if mo:
        c = c + mo * d.xpos[i.object_body][:2]
        v = v + mo * d.qvel[i.obj_dadr: i.obj_dadr + 2]
    return c / (Mr + mo) - ep.c_des_xy, v / (Mr + mo)


class MarginScheduler:
    """Margin-aware time scaling: the largest measured speed level whose predicted margin
    (current CoM state against the region measured for that speed and the current task phase)
    is >= d_min; s_min otherwise. Raising s needs margin >= d_min + hysteresis.
    Re-evaluated every ``period_steps`` control steps; s is rate-limited by the task runner."""

    def __init__(self, lookup: RegionLookup, d_min: float, hysteresis: float = 0.05, period_steps: int = 10,
                 s_min: float = 0.05):
        self.lookup = lookup
        self.d_min = float(d_min)
        self.h = float(hysteresis)
        self.period = int(period_steps)
        self.s_min = float(s_min)
        self.reset(None)

    def reset(self, ep) -> None:
        self.k = 0
        self.s = None
        self.last_margins = {}

    def __call__(self, ep, p: float, t_manip: float) -> float:
        if self.s is not None and self.k % self.period != 0:
            self.k += 1
            return self.s
        self.k += 1
        dxy, vxy = com_state(ep)
        chosen = self.s_min
        for sv in sorted(self.lookup.s_levels, reverse=True):
            m = self.lookup.margin(dxy, vxy, sv, p)
            self.last_margins[sv] = m
            need = self.d_min + (self.h if (self.s is not None and sv > self.s + 1e-9) else 0.0)
            if m >= need:
                chosen = sv
                break
        self.s = max(self.s_min, chosen)
        return self.s
