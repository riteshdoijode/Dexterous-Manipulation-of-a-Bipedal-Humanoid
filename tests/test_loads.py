"""M4 gate: load-region outputs are complete and consistent (configs/loads.yaml)."""
import json

import numpy as np
import pytest

from src.balance.region import boundary_from_result
from src.common.config import RESULTS_DIR, load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _load(factor):
    with open(RESULTS_DIR / f"region_{factor}.json") as f:
        return json.load(f)


def _expected(cfg, factor):
    lc = cfg["loads"]
    if factor == "mass":
        return len(lc["mass"]["levels_kg"])
    if factor == "dynamic":
        return len(lc["dynamic"]["s_levels"]) * len(lc["dynamic"]["p0_levels"])
    return len(lc["extension"]["fractions"])


@pytest.mark.parametrize("factor", ["mass", "dynamic", "extension"])
def test_all_settings_present(cfg, factor):
    d = _load(factor)
    assert not d["quick"]
    assert len(d["settings"]) == _expected(cfg, factor)
    for s in d["settings"]:
        if s["feasible"]:
            assert set(s["regions"]) == set(cfg["loads"]["axes"])
        else:
            assert s["infeasible_reason"]  # never silently dropped


@pytest.mark.parametrize("factor", ["mass", "dynamic", "extension"])
def test_ratios_recomputed(cfg, factor):
    d = _load(factor)
    nl = json.load(open(RESULTS_DIR / "region_noload.json"))
    for s in d["settings"]:
        for axis, res in s["regions"].items():
            g = nl["axes"][axis]["geometry"]
            area = boundary_from_result(res, g["L"], g["omega"]).area()
            a0 = nl["axes"][axis]["summary"]["area_normalised"]
            assert area / a0 == pytest.approx(s["stats"][axis]["area_ratio_vs_noload"], rel=1e-9)


def test_dynamic_grid_complete_for_scheduler(cfg):
    d = _load("dynamic")
    got = {(s["load"]["manip"]["s"], s["load"]["manip"]["p0"]) for s in d["settings"] if s["feasible"]}
    want = {(float(a), float(b)) for a in cfg["loads"]["dynamic"]["s_levels"] for b in cfg["loads"]["dynamic"]["p0_levels"]}
    assert got == want
