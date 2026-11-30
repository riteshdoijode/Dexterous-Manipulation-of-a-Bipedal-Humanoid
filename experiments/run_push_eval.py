"""M5: push-recovery evaluation of methods A (s=1), B (fixed s_B), C (margin-aware scheduler).

Paired design: trial (seed, condition) has the same push direction and onset for every method.
Writes results/raw/<split>[_tag]_<method>.jsonl (one line per trial).
Held-out runs require a clean git tree and a protocol lock matching the current configs.

Usage:
  uv run python experiments/run_push_eval.py --split calibration --methods A [--magnitudes 4 8] [--quick]
  uv run python experiments/run_push_eval.py --split heldout              # frozen protocol only
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from src.common.config import CONFIG_DIR, RESULTS_DIR, config_hash, load_config
from src.common.provenance import git_commit, git_dirty, provenance
from src.sched.margin import MarginScheduler, RegionLookup, com_state
from src.sim.episode import Episode
from src.sim.task import ConstantS, Push, run_task

_W: dict = {}


def load_lookup(cfg) -> RegionLookup:
    import os
    sfx = os.environ.get("REGION_SUFFIX", "")  # debugging only (e.g. "_quick"); never for reported runs
    rd = lambda n: json.load(open(RESULTS_DIR / n))
    return RegionLookup(rd(f"region_dynamic{sfx}.json"), rd(f"region_mass{sfx}.json"), rd("region_noload.json"),
                        float(cfg["eval"]["object_kg"]))


def _init(cfg):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _W["cfg"] = cfg
    ep = Episode(cfg, object_mass=cfg["eval"]["object_kg"])
    ep.settle_snapshot(1.0)
    _W["ep"] = ep
    _W["lookup"] = load_lookup(cfg)


def make_policy(method: str, params: dict):
    cfg, lk = _W["cfg"], _W["lookup"]
    if method == "A":
        return ConstantS(1.0)
    if method == "B":
        return ConstantS(params["s_B"])
    if method == "C":
        sc = cfg["eval"]["scheduler"]
        return MarginScheduler(lk, params["d_min"], sc["hysteresis"], sc["period_steps"], cfg["task"]["reorient"]["s_min"])
    raise ValueError(method)


def trial_push(cfg, seed: int, cond: int, J: float, ep) -> tuple[Push | None, dict]:
    if J == 0:
        return None, {"impulse_Ns": 0.0, "dir_rad": None, "onset_s": None}
    pc = cfg["eval"]["push"]
    rng = np.random.default_rng([seed, cond])
    th = float(rng.uniform(0, 2 * np.pi))
    T_A = float(cfg["task"]["reorient"]["T_nom_s"])
    t0 = float(rng.uniform(*pc["onset_frac"]) * T_A)
    F = J / pc["duration_s"] * np.array([np.cos(th), np.sin(th), 0.0])
    body = ep.m.body(pc["body"]).id
    return Push(t0=t0, duration=pc["duration_s"], force=F, body=body), {"impulse_Ns": J, "dir_rad": th, "onset_s": t0}


def run_job(args) -> dict:
    method, params, seed, cond, J = args
    ep, cfg, lk = _W["ep"], _W["cfg"], _W["lookup"]
    push, pinfo = trial_push(cfg, seed, cond, J, ep)
    pol = make_policy(method, params)
    mfn = lambda e, s, p: lk.margin(*com_state(e), s, p)
    thr = params.get("d_min") if params.get("d_min") is not None else cfg["eval"]["scheduler"]["d_min"]
    r = run_task(ep, cfg, pol, push=push, margin_fn=mfn, margin_threshold=thr)
    r.update({"method": method, "seed": seed, "cond": cond, **pinfo, "params": params})
    tr = r.pop("s_trace")
    r["mean_s"] = float(np.mean([x[1] for x in tr if x[1] > 0])) if tr else None
    return r


def check_lock(cfg) -> None:
    lock_p = CONFIG_DIR / "PROTOCOL_LOCK"
    if not lock_p.exists():
        raise SystemExit("held-out evaluation requires configs/PROTOCOL_LOCK (run calibrate.py --freeze)")
    lock = json.load(open(lock_p))
    if lock["config_hash"] != config_hash(cfg):
        raise SystemExit("config hash differs from PROTOCOL_LOCK: protocol changed after freezing")
    if git_dirty():
        raise SystemExit("git tree is dirty: commit before the held-out run")


def run_eval(pool, cfg, split: str, methods, magnitudes, params: dict, n: int | None = None, tag: str = "") -> dict:
    sd = cfg["eval"]["seeds"][split]
    seeds = list(range(sd["start"], sd["start"] + (n if n is not None else sd["n"])))
    conds = ([0.0] if cfg["eval"]["push"]["include_zero"] else []) + [float(x) for x in magnitudes]
    out = {}
    for method in methods:
        jobs = [(method, params, s, c, J) for c, J in enumerate(conds) for s in seeds]
        t0 = time.time()
        rows = pool.map(run_job, jobs, chunksize=4)
        out[method] = rows
        path = RESULTS_DIR / "raw" / f"{split}{tag}_{method}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(json.dumps({"_provenance": provenance(cfg, seeds={split: [seeds[0], seeds[-1]]}),
                                "conditions_Ns": conds, "params": params}) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")
        fr = {J: np.mean([r["fall"] for r in rows if r["impulse_Ns"] == J]) for J in conds}
        sr = {J: np.mean([r["success"] for r in rows if r["impulse_Ns"] == J]) for J in conds}
        print(f"[{split}{tag}] {method}: n={len(rows)} fall {fr} success {sr} ({time.time() - t0:.0f}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["calibration", "heldout"], required=True)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--magnitudes", nargs="+", type=float, default=None)
    ap.add_argument("--d_min", type=float, default=None)
    ap.add_argument("--s_B", type=float, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config()
    ev = cfg["eval"]
    if args.split == "heldout":
        import os
        if os.environ.get("REGION_SUFFIX"):
            raise SystemExit("REGION_SUFFIX is for debugging only")
        if any(v is not None for v in (args.magnitudes, args.d_min, args.s_B)):
            raise SystemExit("held-out runs use the frozen protocol only (no overrides)")
        check_lock(cfg)
    mags = args.magnitudes if args.magnitudes is not None else ev["push"]["magnitudes_Ns"]
    params = {"d_min": args.d_min if args.d_min is not None else ev["scheduler"]["d_min"],
              "s_B": args.s_B if args.s_B is not None else ev["baseline_B"]["s_B"]}
    methods = args.methods or ev["methods"]
    n = ev["quick_n"] if args.quick else None
    with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        run_eval(pool, cfg, args.split, methods, mags, params, n=n, tag="_quick" if args.quick else "")


if __name__ == "__main__":
    main()
