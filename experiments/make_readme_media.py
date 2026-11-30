"""README media: a close-up recording of the manipulation task, and GIF previews of every video.

GitHub cannot play .mp4 files from a repository inside a README, so every video in results/videos/
gets a GIF preview next to it (same name, .gif). The GIFs are re-encodings of the .mp4s with a label
bar whose text is generated from captions.json and the result files; they add no data of their own.

1. results/videos/task_closeup.mp4 - one unperturbed run of the task (method A: s = 1, no push,
   evaluation object mass), full-body view and close-up side by side, in slow motion. Its outcome is
   added to captions.json under "task_closeup.mp4".
2. results/videos/<name>.gif - a labelled preview of every results/videos/<name>.mp4.

Usage: uv run python experiments/make_readme_media.py [--gifs-only]
Run it after experiments/make_videos.py, which rewrites captions.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.common.config import RESULTS_DIR, load_config
from src.sim.episode import Episode
from src.sim.render import FrameRenderer, make_camera, save_mp4
from src.sim.task import ConstantS, run_task

W, H = 640, 480           # per view, as in make_videos.py
FPS_OUT = 25              # playback rate of the close-up video
SLOW = 4                  # intended slow-motion factor; the exact factor is recomputed from dt
GIF_WIDTH = 960           # GIF previews are scaled to this width
GIF_FPS = 15
GIF_HOLD_S = 1.5          # the last frame is held this long before the GIF loops


def record_task_closeup(cfg: dict) -> tuple[list[np.ndarray], dict]:
    ep = Episode(cfg, object_mass=cfg["eval"]["object_kg"])
    ep.settle_snapshot(1.0)
    dt = ep.m.opt.timestep
    every = max(1, int(round(1.0 / (FPS_OUT * SLOW) / dt)))
    wide = FrameRenderer(ep.m, W, H, make_camera(lookat=(0.1, -0.05, 0.7), distance=2.2, azimuth=210, elevation=-12))
    close = {}
    frames = []

    def cb(e, k):
        if k == 0:
            # aim the close-up at the object's start position, shifted toward the presentation pose
            lk = e.d.xpos[e.i.object_body] + np.array([0.08, 0.0, 0.0])
            close["r"] = FrameRenderer(e.m, W, H, make_camera(lookat=tuple(lk), distance=0.75, azimuth=200, elevation=-28))
        if k % every == 0:
            frames.append(np.concatenate([wide.render(e.d), close["r"].render(e.d)], axis=1))

    res = run_task(ep, cfg, ConstantS(1.0), push=None, frames_cb=cb)
    wide.close()
    close["r"].close()
    slowdown = 1.0 / (every * dt * FPS_OUT)
    keep = ("completed", "completion_time_s", "fall", "dropped", "success", "orient_err_deg")
    caption = {"method": "A", "s": 1.0, "push": None, "object_kg": float(cfg["eval"]["object_kg"]),
               "fps": FPS_OUT, "slowdown": round(slowdown, 3), "left": "full body", "right": "close-up",
               **{k: res[k] for k in keep}}
    return frames, caption


# ---------------------------------------------------------------- GIF previews

def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no scalable default font
        return ImageFont.load_default()


def labels_for(name: str, captions: dict) -> tuple[list[str], str]:
    """(one label per side-by-side pane, footer) for results/videos/<name>.mp4."""
    c = captions.get(f"{name}.mp4", {})
    if name == "push_A_vs_C":
        out = lambda r: f"{'falls' if r['fall'] else 'no fall'}, task {'succeeds' if r['success'] else 'fails'}"
        return ([f"A: s = 1 ({out(c['left'])})", f"C: margin-aware scheduler ({out(c['right'])})"],
                f"same held-out push (seed {c['seed']}, {c['impulse_Ns']:g} N·s); "
                "trial picked by a rule that favours C, so not representative of the aggregate")
    if name == "region_recover_vs_fail":
        return ([f"v0 = {c['left_v0_mps']:.2f} m/s (inside the region)", f"v0 = {c['right_v0_mps']:.2f} m/s (beyond its edge)"],
                f"no load, {c['axis']} axis, COM offset {c['delta_m']:g} m; "
                f"measured region edge at v = {c['region_v_max_at_delta0']:.2f} m/s")
    if name == "task_closeup":
        return ([c["left"], c["right"]],
                f"unperturbed task at s = 1, shown {c['slowdown']:g}x slower than real time: "
                f"-45° yaw of a {c['object_kg']:g} kg box in a palm-up grasp")
    if name == "m2_standing_hold":
        m2 = json.load(open(RESULTS_DIR / "m2_standing.json"))
        return ([f"M2 standing hold: {m2['object_mass_kg']:g} kg object grasped, no push"], "")
    return ([name], "")


def _fit(d: ImageDraw.ImageDraw, text: str, size: int, max_w: float) -> tuple[ImageFont.ImageFont, int]:
    """Largest font size <= size at which text fits in max_w pixels."""
    while size > 10 and d.textlength(text, font=_font(size)) > max_w:
        size -= 1
    return _font(size), size


def label_frame(img: np.ndarray, panes: list[str], footer: str) -> np.ndarray:
    h, w = img.shape[:2]
    fs = max(16, w // 55)
    pad = fs // 2
    out = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    pw = w // len(panes)
    for j, text in enumerate(panes):
        x0 = j * pw
        font, s = _fit(d, text, fs, pw - 4 * pad)
        tw = d.textlength(text, font=font)
        d.rectangle([x0 + pad, pad, x0 + 3 * pad + tw, 3 * pad + s], fill=(0, 0, 0, 170))
        d.text((x0 + 2 * pad, 2 * pad), text, font=font, fill=(255, 255, 255, 255))
        if j:
            d.line([x0, 0, x0, h], fill=(255, 255, 255, 200), width=2)
    if footer:
        font, s = _fit(d, footer, int(fs * 0.85), w - 2 * pad)
        fh = s + 2 * pad
        d.rectangle([0, h - fh, w, h], fill=(0, 0, 0, 170))
        d.text((pad, h - fh + pad), footer, font=font, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(out, over).convert("RGB"))


def make_gif(mp4, gif, panes: list[str], footer: str) -> None:
    rd = imageio.get_reader(mp4)
    fps = rd.get_meta_data()["fps"]
    frames = [label_frame(f, panes, footer) for f in rd]
    rd.close()
    h, w = frames[0].shape[:2]
    vf = (f"fps={min(GIF_FPS, fps)},scale={min(GIF_WIDTH, w)}:-2:flags=lanczos,"
          f"tpad=stop_mode=clone:stop_duration={GIF_HOLD_S},"
          "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-vf", vf, "-loop", "0", str(gif)]
    subprocess.run(cmd, input=np.stack(frames).astype(np.uint8).tobytes(), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gifs-only", action="store_true", help="skip the simulation; only rebuild the GIF previews")
    args = ap.parse_args()
    out = RESULTS_DIR / "videos"
    cap_path = out / "captions.json"
    captions = json.load(open(cap_path)) if cap_path.exists() else {}
    if not args.gifs_only:
        cfg = load_config()
        frames, cap = record_task_closeup(cfg)
        save_mp4(frames, out / "task_closeup.mp4", fps=FPS_OUT)
        captions["task_closeup.mp4"] = cap
        with open(cap_path, "w") as f:
            json.dump(captions, f, indent=1)
        print(json.dumps(cap, indent=1))
    for mp4 in sorted(out.glob("*.mp4")):
        if mp4.stem.endswith("_quick"):
            continue
        panes, footer = labels_for(mp4.stem, captions)
        gif = mp4.with_suffix(".gif")
        make_gif(mp4, gif, panes, footer)
        print(f"{gif.relative_to(RESULTS_DIR.parent)}: {gif.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
