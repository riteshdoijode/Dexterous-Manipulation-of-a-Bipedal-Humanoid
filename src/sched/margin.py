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
