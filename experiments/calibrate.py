"""M5 calibration on CALIBRATION seeds only, then protocol freeze.

Stages (rules fixed in configs/eval.yaml before running):
  1. impulse levels: run A for every candidate impulse; for each target fall rate pick the closest
     candidate (distinct levels).
  2. d_min: run C for each candidate; maximise pooled task success over all conditions (incl. zero
     push); ties -> lower mean completion time.
  3. s_B: bisection on s so B's mean completion time (completed trials, pooled) matches C's.
Writes results/calibration.json and the chosen values into configs/eval.yaml.
`--freeze` writes configs/PROTOCOL_LOCK (config hash + git commit); commit before held-out runs.

Usage: uv run python experiments/calibrate.py [--quick] [--stages 1 2 3] | --freeze
"""
from __future__ import annotations

import argparse
import json
import re
from multiprocessing import Pool

import numpy as np

from experiments.run_push_eval import _init, run_eval
from src.common.config import CONFIG_DIR, RESULTS_DIR, config_hash, load_config
from src.common.provenance import git_commit, git_dirty, provenance


def set_yaml_value(key: str, value) -> None:
    """Replace `key: null`/`key: <value>` (first occurrence) in configs/eval.yaml, keeping comments."""
    p = CONFIG_DIR / "eval.yaml"
    s = p.read_text()
    pat = re.compile(rf"^(\s*{re.escape(key)}:\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
    if not pat.search(s):
        raise KeyError(key)
    s = pat.sub(lambda m: f"{m.group(1)}{json.dumps(value)}{m.group(3)}", s, count=1)
    p.write_text(s)


def mean_completion(rows) -> float:
    t = [r["completion_time_s"] for r in rows if r["completed"]]
    return float(np.mean(t)) if t else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.freeze:
        cfg = load_config()
        ev = cfg["eval"]
        missing = [k for k, v in (("magnitudes_Ns", ev["push"]["magnitudes_Ns"]), ("d_min", ev["scheduler"]["d_min"]),
                                  ("s_B", ev["baseline_B"]["s_B"])) if v is None]
        if missing:
            raise SystemExit(f"cannot freeze, not calibrated: {missing}")
        if git_dirty():
            raise SystemExit("commit the calibrated configs before freezing")
        lock = {"config_hash": config_hash(cfg), "git_commit": git_commit(), "frozen_values": {
            "magnitudes_Ns": ev["push"]["magnitudes_Ns"], "d_min": ev["scheduler"]["d_min"], "s_B": ev["baseline_B"]["s_B"]}}
        (CONFIG_DIR / "PROTOCOL_LOCK").write_text(json.dumps(lock, indent=2) + "\n")
        print("wrote configs/PROTOCOL_LOCK", lock)
        return

    cfg = load_config()
    ev = cfg["eval"]
    n = ev["quick_n"] if args.quick else None
    tag = "_quick" if args.quick else ""
    cal_path = RESULTS_DIR / f"calibration{tag}.json"
    cal = json.load(open(cal_path)) if cal_path.exists() else {}
    with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        if 1 in args.stages:
            cands = ev["push"]["candidate_impulses_Ns"]
            rows = run_eval(pool, cfg, "calibration", ["A"], cands, {"d_min": None, "s_B": None}, n=n, tag=f"{tag}_stage1")["A"]
            fall = {J: float(np.mean([r["fall"] for r in rows if r["impulse_Ns"] == J])) for J in cands}
            chosen, avail = [], list(cands)
            for target in ev["push"]["target_fall_rates_A"]:
                J = min(avail, key=lambda x: (abs(fall[x] - target), x))
                chosen.append(J)
                avail.remove(J)
            chosen = sorted(chosen)
            cal["stage1"] = {"fall_rate_A": fall, "magnitudes_Ns": chosen}
            print("stage 1: A fall rates", fall, "-> magnitudes", chosen)
            if not args.quick:
                set_yaml_value("magnitudes_Ns", chosen)
        mags = cal.get("stage1", {}).get("magnitudes_Ns") or ev["push"]["magnitudes_Ns"]
        if 2 in args.stages:
            res = {}
            for dm in ev["scheduler"]["d_min_candidates"]:
                rows = run_eval(pool, cfg, "calibration", ["C"], mags, {"d_min": dm, "s_B": None}, n=n,
                                tag=f"{tag}_stage2_dmin{dm:g}")["C"]
                res[dm] = {"success": float(np.mean([r["success"] for r in rows])),
                           "fall": float(np.mean([r["fall"] for r in rows])), "mean_completion_s": mean_completion(rows)}
                print(f"stage 2: d_min={dm}: {res[dm]}", flush=True)
            best = max(res, key=lambda k: (res[k]["success"], -res[k]["mean_completion_s"]))
            cal["stage2"] = {"by_d_min": {str(k): v for k, v in res.items()}, "d_min": best}
            print("stage 2 -> d_min", best)
            if not args.quick:
                set_yaml_value("d_min", best)
        if 3 in args.stages:
            dm = cal["stage2"]["d_min"]
            T_C = cal["stage2"]["by_d_min"][str(dm)]["mean_completion_s"]
            lo, hi = float(cfg["task"]["reorient"]["s_min"]), 1.0
            hist = []
            for _ in range(ev["baseline_B"]["bisection_iters"]):
                mid = 0.5 * (lo + hi)
                rows = run_eval(pool, cfg, "calibration", ["B"], mags, {"d_min": None, "s_B": mid}, n=n,
                                tag=f"{tag}_stage3_sB{mid:.4f}")["B"]
                T_B = mean_completion(rows)
                hist.append({"s_B": mid, "mean_completion_s": T_B})
                print(f"stage 3: s_B={mid:.4f} T_B={T_B:.3f} (target T_C={T_C:.3f})", flush=True)
                if T_B > T_C:   # B slower than C -> raise s
                    lo = mid
                else:
                    hi = mid
            sB = min(hist, key=lambda h: abs(h["mean_completion_s"] - T_C))["s_B"]
            cal["stage3"] = {"target_T_C_s": T_C, "history": hist, "s_B": sB}
            print("stage 3 -> s_B", sB)
            if not args.quick:
                set_yaml_value("s_B", round(sB, 4))
    cal["provenance"] = provenance(load_config())
    with open(cal_path, "w") as f:
        json.dump(cal, f, indent=1)
    print("wrote", cal_path)


if __name__ == "__main__":
    main()
