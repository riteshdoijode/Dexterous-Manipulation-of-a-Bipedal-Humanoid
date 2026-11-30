"""M3 gate: no-load balance-region sanity checks (thresholds fixed in configs/region.yaml).

The checks recompute everything from the stored grid in results/region_noload.json.
Gate history (STATUS.md):
- Run v2 (controller before friction compensation) failed two lateral checks, the pooled-|v|
  monotonicity check and symmetry. Per user decision (2026-11-29) both stay exactly as written
  and are reported as failed; results/dev/region_noload_v2_*.json.
- Final run (controller with friction compensation, the one used for all M4/M5 regions):
  monotonicity passes and symmetry still fails (xfail(strict=True), assertion unchanged; pytest
  errors if it starts passing).
"""
import json

import numpy as np
import pytest

from src.balance.region import Load, RegionRunner, boundary_from_result, columns_from_grid, mirror_symdiff, monotone_bins
from src.common.config import RESULTS_DIR, load_config

KNOWN_FAIL = "M3 gate run: lateral check failed; reported as failed per user decision 2026-11-29 (STATUS.md)"


@pytest.fixture(scope="module")
def region():
    with open(RESULTS_DIR / "region_noload.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def tcfg():
    return load_config()["region"]["tests"]


def test_nominal_stance_recoverable_trial():
    cfg = load_config()
    r = RegionRunner(cfg, Load("noload", arm=cfg["region"]["noload_arm"]))
    res = r.run("sagittal", 0.0, 0.0)
    assert res.recoverable, res.reason


@pytest.mark.parametrize("axis", ["sagittal", "lateral"])
def test_region_contains_nominal(region, axis):
    a = region["axes"][axis]
    rb = boundary_from_result(a, a["geometry"]["L"], a["geometry"]["omega"])
    assert rb.contains(0.0, 0.0)[0]
    assert not a["quick"]


@pytest.mark.parametrize("axis", ["sagittal", "lateral"])
def test_higher_velocity_less_recoverable(region, axis):
    ok, bins = monotone_bins(region["axes"][axis])
    assert ok, bins


@pytest.mark.parametrize("axis", ["sagittal", "lateral"])
def test_columns_contiguous(region, tcfg, axis):
    g = region["axes"][axis]["grid"]
    _, st = columns_from_grid(np.asarray(g["delta"]), np.asarray(g["v"]), np.asarray(g["recoverable"], bool))
    assert st["contiguous"] / st["nonempty"] >= tcfg["contiguous_column_fraction_min"]


@pytest.mark.xfail(strict=True, reason=KNOWN_FAIL)
def test_lateral_symmetry(region, tcfg):
    a = region["axes"]["lateral"]
    rb = boundary_from_result(a, a["geometry"]["L"], a["geometry"]["omega"])
    assert mirror_symdiff(rb) <= tcfg["lateral_symmetry_max_symdiff"]
