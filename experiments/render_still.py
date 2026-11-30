"""M1: render a still of the assembled scene (G1 + Dex3 hands + table + object).

Usage: uv run python experiments/render_still.py [--quick] [--out results/m1_still.png]
"""
from __future__ import annotations

import argparse
import json

import mujoco

from src.common.config import RESULTS_DIR, load_config
from src.common.provenance import provenance
from src.model.build import build_model, reset_to_stand
from src.sim.render import FrameRenderer, save_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller image")
    ap.add_argument("--out", default=str(RESULTS_DIR / "m1_still.png"))
    args = ap.parse_args()

    cfg = load_config()
    b = build_model(cfg)
    d = mujoco.MjData(b.model)
    reset_to_stand(b, d)
    w, h = (480, 270) if args.quick else (1280, 720)
    r = FrameRenderer(b.model, width=w, height=h)
    img = r.render(d)
    r.close()
    save_png(img, args.out)
    meta = {
        "provenance": provenance(cfg),
        "nq": b.model.nq,
        "nv": b.model.nv,
        "nu": b.model.nu,
        "robot_mass_kg": float(b.model.body_subtreemass[1]),
        "image": args.out,
    }
    with open(str(args.out).rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
