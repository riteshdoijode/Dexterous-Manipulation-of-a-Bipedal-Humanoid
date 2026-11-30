"""M2: double-support standing with the object grasped and held (gate run + video).

Usage: uv run python experiments/run_standing.py [--quick] [--no-video]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src.common.config import RESULTS_DIR, load_config
from src.common.provenance import provenance
from src.sim.episode import Episode
from src.sim.metrics import standing_metrics


def run(cfg: dict, duration: float | None = None, video_path=None, video_s: float = 5.0) -> tuple[dict, Episode]:
    gate = dict(cfg["task"]["standing_gate"])
    if duration is not None:
        gate["duration_s"] = duration
    ep = Episode(cfg)
    ep.reset()
    frames, renderer = [], None
    if video_path is not None:
        from src.sim.render import FrameRenderer, make_camera
        renderer = FrameRenderer(ep.m, 960, 540, make_camera(lookat=(0.15, -0.1, 0.7), distance=2.0, azimuth=210, elevation=-12))
    n = int(round((gate["settle_s"] + gate["duration_s"]) / ep.m.opt.timestep))
    every = max(1, int(round(1 / 30 / ep.m.opt.timestep)))
    t0 = time.time()
    for k in range(n):
        ep.step()
        if renderer is not None and k % every == 0 and ep.t <= video_s:
            frames.append(renderer.render(ep.d))
    wall = time.time() - t0
    met = standing_metrics(ep, gate)
    met["wall_s"] = wall
    met["sim_s"] = ep.t
    if renderer is not None:
        from src.sim.render import save_mp4
        save_mp4(frames, video_path, fps=30)
        renderer.close()
    return met, ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 s instead of the gate duration")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    video = None if args.no_video else RESULTS_DIR / "videos" / ("m2_standing_hold_quick.mp4" if args.quick else "m2_standing_hold.mp4")
    met, ep = run(cfg, duration=2.0 if args.quick else None, video_path=video)
    out = RESULTS_DIR / ("m2_standing_quick.json" if args.quick else "m2_standing.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"provenance": provenance(cfg), "object_mass_kg": ep.obj_mass, "metrics": met,
                   "gate": cfg["task"]["standing_gate"], "video": str(video) if video else None}, f, indent=2)
    for k, v in met["checks"].items():
        print(f"  {k:<22s} {'PASS' if v else 'FAIL'}")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in met.items() if k != "checks"})
    print("GATE", "PASSED" if met["passed"] else "FAILED", f"-> {out}")


if __name__ == "__main__":
    main()
