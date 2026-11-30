"""M5/M6: held-out evaluation artifacts are paired, complete, protocol-locked, and the summary is
recomputable from the raw results."""
import json

import numpy as np
import pytest

from src.common.config import CONFIG_DIR, RESULTS_DIR, load_config


def _raw(m):
    lines = [json.loads(x) for x in open(RESULTS_DIR / "raw" / f"heldout_{m}.jsonl")]
    return lines[0], lines[1:]


@pytest.fixture(scope="module")
def raw():
    return {m: _raw(m) for m in ("A", "B", "C")}


def test_protocol_lock_matches_raw(raw):
    lock = json.load(open(CONFIG_DIR / "PROTOCOL_LOCK"))
    for m, (hdr, _) in raw.items():
        prov = hdr["_provenance"]
        assert prov["config_hash"] == lock["config_hash"], m
        assert prov["git_dirty"] is False, m


def test_complete_and_paired(raw):
    cfg = load_config()["eval"]
    conds = [0.0] + [float(x) for x in cfg["push"]["magnitudes_Ns"]]
    n = cfg["seeds"]["heldout"]["n"]
    keysets = {}
    for m, (hdr, rows) in raw.items():
        assert hdr["conditions_Ns"] == conds
        assert len(rows) == n * len(conds)
        assert {r["seed"] for r in rows} == set(range(cfg["seeds"]["heldout"]["start"], cfg["seeds"]["heldout"]["start"] + n))
        keysets[m] = {(r["seed"], r["cond"]): (r["impulse_Ns"], r["dir_rad"], r["onset_s"]) for r in rows}
    assert keysets["A"] == keysets["B"] == keysets["C"]


def test_summary_recomputed_from_raw(raw):
    S = json.load(open(RESULTS_DIR / "summary.json"))
    fall = {m: np.mean([r["fall"] for r in rows if r["impulse_Ns"] > 0]) for m, (_, rows) in raw.items()}
    assert S["sched"]["fall_ours_pct"] == pytest.approx(100 * fall["C"])
    assert S["sched"]["fall_base_pct"] == pytest.approx(100 * min(fall["A"], fall["B"]))
    succ = np.mean([r["success"] for r in raw["C"][1] if r["impulse_Ns"] > 0])
    assert S["sched"]["success_pct"] == pytest.approx(100 * succ)
    base = "A" if fall["A"] <= fall["B"] else "B"
    eb = np.mean([r["energy_J"] for r in raw[base][1] if r["impulse_Ns"] > 0])
    ec = np.mean([r["energy_J"] for r in raw["C"][1] if r["impulse_Ns"] > 0])
    assert S["sched"]["energy_delta_pct"] == pytest.approx(100 * (ec - eb) / eb)
    assert S["sched"]["n_trials"] == load_config()["eval"]["seeds"]["heldout"]["n"]
