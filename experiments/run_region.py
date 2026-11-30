"""M3: no-load COM position-velocity balance regions (sagittal + lateral) from whole-body sim.

Writes results/region_noload.json and results/plots/region_noload_<axis>.png.
Usage: uv run python experiments/run_region.py [--quick] [--axes sagittal lateral] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.balance.region import (Load, RegionRunner, _worker_init, boundary_from_result, compute_region,  # noqa: E402
                                iou, lip_region, mirror_symdiff, monotone_bins, support_geometry)
from src.common.config import RESULTS_DIR, load_config  # noqa: E402
from src.common.provenance import provenance  # noqa: E402

BLUE, ORANGE, GRAY, TEXT2 = "#257de0", "#f47230", "#9c9c9c", "#666666"


def axis_geometry(cfg: dict, axis: str) -> dict:
    r = RegionRunner(cfg, Load("noload", arm=cfg["region"]["noload_arm"]))
    L, lo, hi = support_geometry(r.ep, axis)
    zc = r.ep.com_z
    return {"L": L, "support_lo": lo, "support_hi": hi, "com_z": zc, "omega": float(np.sqrt(9.81 / zc))}


def summarize_axis(res: dict, geom: dict) -> dict:
    rb = boundary_from_result(res, geom["L"], geom["omega"])
    deltas = np.asarray(res["grid"]["delta"])
    vs = np.asarray(res["grid"]["v"])
    lip = lip_region(geom["L"], geom["support_lo"], geom["support_hi"], geom["omega"], deltas)
    mono_ok, mono = monotone_bins(res)
    st = res["column_stats"]
    out = {
        "area_normalised": rb.area(),
        "extents": rb.extents(),
        "nominal_recoverable": bool(rb.contains(0.0, 0.0)[0]),
        "nominal_signed_distance": float(rb.signed_distance(0.0, 0.0)[0]),
        "monotone_bins_ok": mono_ok,
        "monotone_bins": mono,
        "contiguous_column_fraction": st["contiguous"] / max(1, st["nonempty"]),
        "lip_iou": iou(rb, lip, (deltas.min(), deltas.max()), (vs.min(), vs.max())),
        "lip_area_normalised_within_grid": None,
    }
    if res["axis"] == "lateral":
        out["mirror_symdiff"] = mirror_symdiff(rb)
    return out


def plot_axis(res: dict, geom: dict, summ: dict, path) -> None:
    rb = boundary_from_result(res, geom["L"], geom["omega"])
    deltas = np.asarray(res["grid"]["delta"])
    vs = np.asarray(res["grid"]["v"])
    rec = np.asarray(res["grid"]["recoverable"], bool)
    D, V = np.meshgrid(deltas, vs, indexing="ij")
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    P = rb.polygon()
    if len(P):
        Pp = np.column_stack([P[:, 0] * rb.L, P[:, 1] * rb.omega * rb.L])
        ax.fill(Pp[:, 0], Pp[:, 1], color=BLUE, alpha=0.18, lw=0, zorder=1)
        ax.plot(np.r_[Pp[:, 0], Pp[0, 0]], np.r_[Pp[:, 1], Pp[0, 1]], color=BLUE, lw=2, zorder=3,
                label="recoverable region (whole-body sim)")
    dd = np.linspace(deltas.min(), deltas.max(), 50)
    for k, b in enumerate((geom["support_lo"], geom["support_hi"])):
        ax.plot(dd, (b - dd) * geom["omega"], color=ORANGE, lw=2, ls="--", zorder=2,
                label="LIP capture-point bounds (reference)" if k == 0 else None)
    ax.scatter(D[rec], V[rec], s=22, color=BLUE, edgecolor="white", linewidth=0.8, zorder=4, label="grid: recovered")
    ax.scatter(D[~rec], V[~rec], s=22, marker="x", color=GRAY, linewidth=1.2, zorder=4, label="grid: not recovered")
    for b in (geom["support_lo"], geom["support_hi"]):
        ax.axvline(b, color=GRAY, lw=0.8, ls=":", zorder=0)
    ax.axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax.set_xlim(deltas.min(), deltas.max())
    ax.set_ylim(vs.min(), vs.max())
    name = {"sagittal": "x", "lateral": "y"}[res["axis"]]
    ax.set_xlabel(f"COM offset from support centre, {name} [m]  (dotted: support edges)")
    ax.set_ylabel(f"COM velocity, v{name} [m/s]")
    ax.set_title(f"No-load balance region, {res['axis']} axis", loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--axes", nargs="+", default=["sagittal", "lateral"])
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config()
    load = Load("noload", arm=cfg["region"]["noload_arm"])
    out = {"provenance": provenance(cfg), "load": load.__dict__, "axes": {}}
    t0 = time.time()
    with Pool(args.workers, initializer=_worker_init, initargs=(cfg,)) as pool:
        for axis in args.axes:
            geom = axis_geometry(cfg, axis)
            res = compute_region(pool, cfg, load, axis, quick=args.quick)
            summ = summarize_axis(res, geom)
            res.update({"geometry": geom, "summary": summ})
            out["axes"][axis] = res
            tag = "_quick" if args.quick else ""
            plot_axis(res, geom, summ, RESULTS_DIR / "plots" / f"region_noload_{axis}{tag}.png")
            print(f"[{axis}] trials={res['n_trials']} area={summ['area_normalised']:.3f} extents={summ['extents']} "
                  f"nominal_rec={summ['nominal_recoverable']} mono={summ['monotone_bins_ok']} "
                  f"contig={summ['contiguous_column_fraction']:.2f} lip_iou={summ['lip_iou']:.2f}"
                  + (f" symdiff={summ['mirror_symdiff']:.3f}" if axis == "lateral" else "") + f"  ({time.time() - t0:.0f}s)")
    path = RESULTS_DIR / ("region_noload_quick.json" if args.quick else "region_noload.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
