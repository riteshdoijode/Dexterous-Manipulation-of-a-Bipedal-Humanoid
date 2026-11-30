"""M3 gate: no-load balance-region sanity checks (thresholds fixed in configs/region.yaml).

The checks recompute everything from the stored grid in results/region_noload.json.
Gate history (STATUS.md, README "Deviations"). Assertions and thresholds have never changed:
- v2 (controller before friction compensation): lateral pooled-|v| monotonicity FAILED, symmetry
  FAILED (0.224). User decision 2026-11-29: report as failed, continue.
- v3 (friction compensation, manipulating arm free in the initial-state IK): monotonicity passed,
  symmetry FAILED (0.195).
- Final (v4; initial states lean through the legs with BOTH arms fixed relative to the torso, the
  convention needed for comparable M4 load regions): all checks pass, symmetry 0.000. The
  asymmetric edge column (delta = +-0.133 m) is IK-infeasible on both sides under this
  convention; its asymmetry in v2/v3 was never explained. Results: results/dev/.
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


def test_lateral_symmetry(region, tcfg):
    a = region["axes"]["lateral"]
    rb = boundary_from_result(a, a["geometry"]["L"], a["geometry"]["omega"])
    assert mirror_symdiff(rb) <= tcfg["lateral_symmetry_max_symdiff"]
