"""M6 videos (re-simulated deterministically; trials are chosen by fixed rules, not by hand).

1. results/videos/m2_standing_hold.mp4  - produced by experiments/run_standing.py
2. results/videos/push_A_vs_C.mp4       - side by side, same held-out push. Rule: the first held-out
   trial (by impulse descending, then seed) where A falls and C succeeds; if none exists, the first
   trial at the largest impulse. The caption file states which rule applied.
3. results/videos/region_recover_vs_fail.mp4 - no-load sagittal trials at delta = 0: v inside the
   measured region (v_hi - 0.05 m/s) vs outside it (v_hi + 0.10 m/s).
Usage: uv run python experiments/make_videos.py [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.run_push_eval import load_lookup, trial_push
from src.balance.region import Load, RegionRunner, boundary_from_result
from src.common.config import RESULTS_DIR, load_config
from src.sched.margin import MarginScheduler
from src.sim.episode import Episode
from src.sim.render import FrameRenderer, make_camera, save_mp4
from src.sim.task import ConstantS, run_task

W, H = 640, 480


def record_task(cfg, method: str, params: dict, seed: int, cond: int, J: float) -> tuple[list, dict]:
    ep = Episode(cfg, object_mass=cfg["eval"]["object_kg"])
    ep.settle_snapshot(1.0)
    lk = load_lookup(cfg)
    if method == "A":
        pol = ConstantS(1.0)
    elif method == "B":
        pol = ConstantS(params["s_B"])
    else:
        sc = cfg["eval"]["scheduler"]
        pol = MarginScheduler(lk, params["d_min"], sc["hysteresis"], sc["period_steps"], cfg["task"]["reorient"]["s_min"])
    push, _ = trial_push(cfg, seed, cond, J, ep)
    r = FrameRenderer(ep.m, W, H, make_camera(lookat=(0.1, -0.05, 0.7), distance=2.2, azimuth=210, elevation=-12))
    frames = []
    every = max(1, int(round(1 / 30 / ep.m.opt.timestep)))
    res = run_task(ep, cfg, pol, push=push, frames_cb=lambda e, k: frames.append(r.render(e.d)) if k % every == 0 else None)
    r.close()
    return frames, res


def side_by_side(fa: list, fb: list) -> list:
    n = max(len(fa), len(fb))
    pad = lambda f, k: f[min(k, len(f) - 1)]
    return [np.concatenate([pad(fa, k), pad(fb, k)], axis=1) for k in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = RESULTS_DIR / "videos"
    out.mkdir(parents=True, exist_ok=True)
    captions = {}
    # ---- 2. A vs C
    tag = "_quick" if args.quick else ""
    rows = {}
    for m in ("A", "C"):
        lines = [json.loads(x) for x in open(RESULTS_DIR / "raw" / f"heldout{tag}_{m}.jsonl")]
        rows[m] = {(r["seed"], r["cond"]): r for r in lines[1:]}
        params = lines[0]["params"]
    keys = sorted(rows["A"], key=lambda k: (-rows["A"][k]["impulse_Ns"], k[0]))
    pick = next((k for k in keys if rows["A"][k]["fall"] and rows["C"][k]["success"] and k in rows["C"]), None)
    rule = "first held-out trial (largest impulse first) where A falls and C succeeds"
    if pick is None:
        pick = keys[0]
        rule = "no trial with A falling and C succeeding; first trial at the largest impulse"
    seed, cond = pick
    J = rows["A"][pick]["impulse_Ns"]
    fa, ra = record_task(cfg, "A", params, seed, cond, J)
    fc, rc = record_task(cfg, "C", params, seed, cond, J)
    save_mp4(side_by_side(fa, fc), out / "push_A_vs_C.mp4", fps=30)
    captions["push_A_vs_C.mp4"] = {"rule": rule, "seed": seed, "cond": cond, "impulse_Ns": J,
                                   "left": {"method": "A", "fall": ra["fall"], "success": ra["success"]},
                                   "right": {"method": "C", "fall": rc["fall"], "success": rc["success"]},
                                   "matches_raw": bool(ra["fall"] == rows["A"][pick]["fall"] and rc["fall"] == rows["C"][pick]["fall"])}
    # ---- 3. region recover vs fail (no-load, sagittal, delta = 0)
    nl = json.load(open(RESULTS_DIR / "region_noload.json"))["axes"]["sagittal"]
    rb = boundary_from_result(nl, nl["geometry"]["L"], nl["geometry"]["omega"])
    vhi = rb.extents()["v_max_at_delta0"]
    rr = RegionRunner(cfg, Load("noload", arm=cfg["region"]["noload_arm"]))
    clips, res = [], []
    for v in (vhi - 0.05, vhi + 0.10):
        q, qd, _ = rr.initial_state("sagittal", 0.0, float(v))
        ep = rr.ep
        ep.reset_state(q, qd)
        r = FrameRenderer(ep.m, W, H, make_camera(lookat=(0.05, 0.0, 0.6), distance=2.0, azimuth=270, elevation=-8))
        frames, every = [], max(1, int(round(1 / 30 / ep.m.opt.timestep)))
        for k in range(int(2.0 / ep.m.opt.timestep)):
            ep.step()
            if k % every == 0:
                frames.append(r.render(ep.d))
        r.close()
        clips.append(frames)
        res.append(float(v))
    save_mp4(side_by_side(*clips), out / "region_recover_vs_fail.mp4", fps=30)
    captions["region_recover_vs_fail.mp4"] = {"left_v0_mps": res[0], "right_v0_mps": res[1], "delta_m": 0.0,
                                              "region_v_max_at_delta0": vhi, "axis": "sagittal", "load": "none"}
    with open(out / "captions.json", "w") as f:
        json.dump(captions, f, indent=1)
    print(json.dumps(captions, indent=1))


if __name__ == "__main__":
    main()
