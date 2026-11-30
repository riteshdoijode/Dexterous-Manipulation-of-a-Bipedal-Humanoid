"""Signed, normalised margin: 1 at nominal (no-load), 0 on the boundary, < 0 outside."""
import json

import numpy as np
import pytest

from src.balance.region import boundary_from_result
from src.common.config import RESULTS_DIR
from src.sched.margin import Margin, RegionBoundary, signed_distance


def _square_region():
    # columns delta = -1..1, v in [-1, 1]  ->  normalised square of half-width 1 (L = 1, omega = 1)
    d = np.linspace(-1, 1, 5)
    return RegionBoundary("test", d, -np.ones(5), np.ones(5), 1.0, 1.0)


def test_signed_distance_square():
    rb = _square_region()
    assert rb.signed_distance(0.0, 0.0)[0] == pytest.approx(1.0)
    assert rb.signed_distance(0.5, 0.0)[0] == pytest.approx(0.5)
    assert rb.signed_distance(2.0, 0.0)[0] == pytest.approx(-1.0)
    assert rb.area() == pytest.approx(4.0)


def test_margin_unit_at_nominal_zero_on_boundary_negative_outside():
    rb = _square_region()
    m = Margin(rb, rb)
    assert m(0.0, 0.0)[0] == pytest.approx(1.0)
    P = rb.polygon()
    edge_mid = 0.5 * (P + np.roll(P, -1, axis=0))
    pts = np.vstack([P, edge_mid])
    assert np.max(np.abs(signed_distance(P, pts))) <= 1e-6
    assert m(1.5, 0.0)[0] < 0 and m(0.0, -1.2)[0] < 0


@pytest.mark.parametrize("axis", ["sagittal", "lateral"])
def test_margin_on_computed_region(axis):
    with open(RESULTS_DIR / "region_noload.json") as f:
        a = json.load(f)["axes"][axis]
    rb = boundary_from_result(a, a["geometry"]["L"], a["geometry"]["omega"])
    m = Margin(rb, rb)
    assert m(0.0, 0.0)[0] == pytest.approx(1.0)
    P = rb.polygon()
    on_boundary = signed_distance(P, P)
    assert np.max(np.abs(on_boundary)) <= 1e-6
    vmax = np.nanmax(rb.v_hi)
    assert m(0.0, vmax + 0.2)[0] < 0
