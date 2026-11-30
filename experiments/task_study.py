"""Unperturbed task study (before M4): choose T_nom and the orientation tolerance.

Runs the reorientation task without pushes for candidate nominal durations T_nom at s = 1
and at a slow speed, for several object masses. Decision rule (fixed before running, see
configs/task.yaml comments): T_nom = the smallest candidate for which the s = 1 task with the
default 0.5 kg object completes without fall or drop in every repetition; the orientation
tolerance is set from the slow-speed (quasi-static) orientation errors.

Usage: uv run python experiments/task_study.py [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool

import numpy as np

from src.common.config import RESULTS_DIR, deep_update, load_config
from src.common.provenance import provenance
from src.sim.episode import Episode
from src.sim.task import ConstantS, run_task

_EP = {}


def job(args):
    cfg, T_nom, mass, s = args
    cfg = deep_update(cfg, {"task": {"reorient": {"T_nom_s": T_nom}}, "eval": {"success": {"orient_tol_deg": 180.0}}})
    key = mass
    if key not in _EP:
        ep = Episode(cfg, object_mass=mass)
        ep.settle_snapshot(1.0)
        _EP[key] = ep
    ep = _EP[key]
    ep.cfg = cfg
    r = run_task(ep, cfg, ConstantS(s))
    dist = float(np.linalg.norm(np.subtract(cfg["task"]["reorient"]["present_pos"], cfg["task"]["reorient"]["hold_pos"])))
    r.update({"T_nom_s": T_nom, "mass_kg": mass, "s": s,
              "peak_hand_acc_ref": 10 / np.sqrt(3) * dist * (s / T_nom) ** 2})
    r.pop("s_trace")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    T_cands = [0.6] if args.quick else [0.4, 0.5, 0.6, 0.8, 1.0]
    masses = [0.5] if args.quick else [0.5, 1.0, 2.0]
    speeds = [1.0, 0.1]
    jobs = [(cfg, T, ms, s) for T, ms, s in itertools.product(T_cands, masses, speeds)]
    with Pool(10) as pool:
        rows = pool.map(job, jobs)
    for r in rows:
        print(f"T_nom={r['T_nom_s']:.1f} mass={r['mass_kg']:.1f} s={r['s']:.2f}: completed={r['completed']} fall={r['fall']} "
              f"drop={r['dropped']} orient_err={r['orient_err_deg']:.1f} deg peak_acc_ref={r['peak_hand_acc_ref']:.2f} "
              f"peak_tau={r['peak_tau_ratio']:.2f} qp_fail={r['qp_failures']} t_compl={r['completion_time_s']}")
    out = RESULTS_DIR / ("task_study_quick.json" if args.quick else "task_study.json")
    with open(out, "w") as f:
        json.dump({"provenance": provenance(cfg), "rows": rows}, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
