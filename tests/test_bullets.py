"""make_bullets.py: exits non-zero on missing values; skips non-positive effects with a warning.
(Synthetic summaries below are test fixtures, not results.)"""
import json
import subprocess
import sys

from src.common.config import REPO_ROOT

BASE = {"region": {"factor": "arm extension", "shrink_pct": 12.34, "setting": "hand 0.45 m forward (100% of reach)"},
        "sched": {"margin": "at a normalised margin of at least 0.2 (90% of control updates)", "fall_base_pct": 40.0,
                  "fall_ours_pct": 30.0, "n_trials": 100, "success_pct": 65.0, "energy_delta_pct": -5.0}}


def run(tmp_path, data):
    p = tmp_path / "summary.json"
    p.write_text(json.dumps(data))
    return subprocess.run([sys.executable, str(REPO_ROOT / "make_bullets.py"), str(p)], capture_output=True, text=True)


def test_two_bullets(tmp_path):
    r = run(tmp_path, BASE)
    assert r.returncode == 0
    lines = [x for x in r.stdout.splitlines() if x.startswith(r"\item")]
    assert len(lines) == 2
    assert r"12.3\%" in lines[0] and r"(100\% of reach)" in lines[0]
    assert r"from 40.0\% to 30.0\%" in lines[1] and r"5.0\% less energy" in lines[1]


def test_missing_value_nonzero_exit(tmp_path):
    bad = json.loads(json.dumps(BASE))
    bad["sched"]["success_pct"] = None
    r = run(tmp_path, bad)
    assert r.returncode != 0 and "missing" in r.stderr


def test_skip_non_positive(tmp_path):
    d = json.loads(json.dumps(BASE))
    d["region"]["shrink_pct"] = -1.0
    d["sched"]["fall_ours_pct"] = 45.0
    r = run(tmp_path, d)
    assert r.returncode == 0
    assert r.stdout.strip() == ""
    assert r.stderr.count("warning: skipping") == 2
