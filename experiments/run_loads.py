"""M4: balance regions under manipulation loads (configs/loads.yaml).

Factors: (a) static object mass, (b) dynamic manipulation (task during recovery, R(s, p0)),
(c) arm extension. Writes results/region_{mass,dynamic,extension}.json and plots.
Usage: uv run python experiments/run_loads.py [--quick] [--factors mass dynamic extension] [--workers N]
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

from src.balance.init_state import stance_ik  # noqa: E402
from src.balance.region import Load, RegionRunner, _worker_init, boundary_from_result, compute_region  # noqa: E402
from src.common.config import RESULTS_DIR, load_config  # noqa: E402
from src.common.provenance import provenance  # noqa: E402

BLUE_RAMP = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CAT = ["#257de0", "#f47230"]
GRAY, TEXT2 = "#9c9c9c", "#666666"


def max_reach_x(cfg) -> float:
    lc = cfg["loads"]["extension"]["reach_search"]
    r = RegionRunner(cfg, Load("reach", object_mass=cfg["loads"]["extension"]["object_kg"]))
    ep = r.ep
    r0 = ep.traj.ref(0.0)
    best, q = float(r0.pos[0]), ep.q_nom
    for x in np.arange(r0.pos[0], r0.pos[0] + lc["max_extra"] + 1e-9, lc["dx"]):
        p = r0.pos.copy()
        p[0] = x
        q, info = stance_ik(ep.b, ep.fr.support_center, cfg["task"]["stance"]["pelvis_height"], hand_targets={ep.side: (p, r0.rot)},
                            q_init=q, posture_q=ep.q_nom, foot_ref=ep.fr, iters=300, tol=1e-7)
        if info["hand_err"][0] < lc["hand_err_tol"] and info["com_err"] < 2e-3 and info["foot_err"] < 1e-3:
            best = float(x)
        else:
            break
    return best


def factor_loads(cfg, factor: str, quick: bool) -> list[tuple[str, float, Load]]:
    """(setting label, numeric level, Load)."""
    lc = cfg["loads"]
    out = []
    if factor == "mass":
        lv = lc["mass"]["levels_kg"]
        lv = [0.0, 0.5, 2.0] if quick else lv
        for m in lv:
            out.append((f"{m:g} kg object", m, Load(f"mass_{m:g}", object_mass=(m if m > 0 else None), arm="hold")))
    elif factor == "dynamic":
        d = lc["dynamic"]
        S = [0.25, 1.0] if quick else d["s_levels"]
        P = [0.0] if quick else d["p0_levels"]
        for s in S:
            for p0 in P:
                out.append((f"task speed s={s:g}, start phase p0={p0:g}", s,
                            Load(f"dyn_s{s:g}_p{p0:g}", object_mass=d["object_kg"], manip={"s": float(s), "p0": float(p0)})))
    elif factor == "extension":
        e = lc["extension"]
        x0 = float(cfg["task"]["reorient"]["hold_pos"][0])
        xmax = max_reach_x(cfg)
        fr = [0.0, 1.0] if quick else e["fractions"]
        for f in fr:
            x = x0 + f * (xmax - x0)
            hp = list(cfg["task"]["reorient"]["hold_pos"])
            hp[0] = round(x, 4)
            out.append((f"hand {x:.3f} m forward ({100 * f:.0f}% of reach)", f,
                        Load(f"ext_{f:g}", object_mass=e["object_kg"], hold_pos=hp)))
    return out


def region_stats(res: dict, geom: dict) -> dict:
    rb = boundary_from_result(res, geom["L"], geom["omega"])
    reasons = np.asarray(res["grid"]["reason"])
    return {"area_normalised": rb.area(), "extents": rb.extents(),
            "ik_infeasible_frac": float(np.mean(reasons == "ik_infeasible")),
            "drop_frac": float(np.mean(np.asarray(res["grid"]["dropped"]))),
            "nominal_recoverable": bool(rb.contains(0.0, 0.0)[0])}


def feasible(cfg, load: Load) -> tuple[bool, str]:
    if load.object_mass is None:
        return True, ""
    r = RegionRunner(cfg, load)
    if r.snapshot["dropped"]:
        return False, "object dropped during grasp settling at the nominal state (grasp cannot hold this load)"
    return True, ""


def plot_factor(factor: str, out: dict, noload: dict, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, axis in zip(axes, out["axes"]):
        nb = noload["axes"][axis]
        g = nb["geometry"]
        rb0 = boundary_from_result(nb, g["L"], g["omega"])
        P0 = rb0.polygon()
        ax.plot(np.r_[P0[:, 0], P0[0, 0]] * g["L"], np.r_[P0[:, 1], P0[0, 1]] * g["omega"] * g["L"], color=GRAY, lw=2, ls="--", label="no load")
        sets = [s for s in out["settings"] if s["feasible"] and (factor != "dynamic" or s["p0"] == 0.0)]
        for k, s in enumerate(sets):
            res = s["regions"][axis]
            rb = boundary_from_result(res, g["L"], g["omega"])
            P = rb.polygon()
            if len(P):
                col = BLUE_RAMP[min(len(BLUE_RAMP) - 1, int(round(k * (len(BLUE_RAMP) - 1) / max(1, len(sets) - 1))))]
                ax.plot(np.r_[P[:, 0], P[0, 0]] * g["L"], np.r_[P[:, 1], P[0, 1]] * g["omega"] * g["L"], color=col, lw=2, label=s["setting"])
        ax.set_xlabel(f"COM offset, {'x' if axis == 'sagittal' else 'y'} [m]")
        ax.set_ylabel("COM velocity [m/s]")
        ax.set_title(f"{axis}", loc="left", fontsize=10)
        ax.axhline(0, color="#dddddd", lw=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TEXT2)
    hs, ls = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    fig.legend(list(hs.values()), list(hs.keys()), fontsize=7, frameon=False, loc="lower center", ncol=3)
    title = {"mass": "Region vs static object mass (hold pose)", "dynamic": "Region vs task speed s (start phase p0 = 0)",
             "extension": "Region vs arm extension (0.5 kg)"}[factor]
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_ratios(factor: str, out: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    for c, axis in zip(CAT, out["axes"]):
        if factor == "dynamic":
            # x: measured peak hand acceleration (mean over start phases); y: worst-case and mean area ratio
            byS = {}
            for s in out["settings"]:
                if s["feasible"]:
                    byS.setdefault(s["level"], []).append(s)
            xs = sorted(byS)
            acc = [out["unperturbed_peak_hand_acc"][f"{k:g}"] for k in xs]
            worst = [min(v["stats"][axis]["area_ratio_vs_noload"] for v in byS[k]) for k in xs]
            mean = [np.mean([v["stats"][axis]["area_ratio_vs_noload"] for v in byS[k]]) for k in xs]
            ax.plot(acc, mean, "-o", color=c, lw=2, ms=6, label=f"{axis}: mean over p0")
            ax.plot(acc, worst, "--o", color=c, lw=2, ms=6, mfc="white", label=f"{axis}: worst p0")
            ax.set_xlabel("measured peak hand acceleration of the unperturbed task at speed s [m/s²]")
            for k, xv in zip(xs, acc):
                ax.annotate(f"s={k:g}", (xv, 1.0), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=TEXT2)
        else:
            pts = [(s["level"], s["stats"][axis]["area_ratio_vs_noload"]) for s in out["settings"] if s["feasible"]]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=c, lw=2, ms=6, label=axis)
            ax.set_xlabel({"mass": "object mass [kg]", "extension": "arm extension [fraction of reach]"}[factor])
    ax.axhline(1.0, color=GRAY, lw=1, ls=":")
    ax.set_ylabel("region area / no-load area")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def unperturbed_hand_acc(cfg, s_levels) -> dict:
    """Peak grasp-site acceleration (20 ms finite difference) of the full task from p = 0 at speed s,
    starting at the nominal state with no perturbation (manipulation-induced acceleration)."""
    out = {}
    T = float(cfg["task"]["reorient"]["T_nom_s"])
    for sv in s_levels:
        r = RegionRunner(cfg, Load("acc", object_mass=cfg["loads"]["dynamic"]["object_kg"], manip={"s": float(sv), "p0": 0.0}))
        res = r.run("sagittal", 0.0, 0.0, horizon=T / sv + 0.3)
        out[f"{sv:g}"] = res.extra["meas_hand_acc"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--factors", nargs="+", default=["mass", "extension", "dynamic"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--replot", action="store_true", help="recompute unperturbed hand acc + plots from existing JSONs")
    args = ap.parse_args()
    cfg = load_config()
    with open(RESULTS_DIR / "region_noload.json") as f:
        noload = json.load(f)
    tag = "_quick" if args.quick else ""
    if args.replot:
        for factor in args.factors:
            p_ = RESULTS_DIR / f"region_{factor}{tag}.json"
            out = json.load(open(p_))
            if factor == "dynamic":
                out["unperturbed_peak_hand_acc"] = unperturbed_hand_acc(cfg, sorted({s_["level"] for s_ in out["settings"]}))
                json.dump(out, open(p_, "w"), indent=1)
            plot_factor(factor, out, noload, RESULTS_DIR / "plots" / f"region_{factor}{tag}.png")
            plot_ratios(factor, out, RESULTS_DIR / "plots" / f"region_{factor}_ratio{tag}.png")
        return
    t0 = time.time()
    with Pool(args.workers, initializer=_worker_init, initargs=(cfg,)) as pool:
        for factor in args.factors:
            out = {"provenance": provenance(cfg), "factor": factor, "axes": cfg["loads"]["axes"], "quick": args.quick,
                   "noload_area": {a: noload["axes"][a]["summary"]["area_normalised"] for a in cfg["loads"]["axes"]},
                   "settings": []}
            zero_area = {}
            for label, level, load in factor_loads(cfg, factor, args.quick):
                ok, why = feasible(cfg, load)
                entry = {"setting": label, "level": level, "load": load.__dict__, "feasible": ok, "infeasible_reason": why,
                         "p0": (load.manip or {}).get("p0"), "regions": {}, "stats": {}}
                if ok:
                    for axis in cfg["loads"]["axes"]:
                        geom = noload["axes"][axis]["geometry"]
                        res = compute_region(pool, cfg, load, axis, quick=args.quick)
                        st = region_stats(res, geom)
                        a0 = out["noload_area"][axis]
                        st["area_ratio_vs_noload"] = st["area_normalised"] / a0
                        st["shrink_pct_vs_noload"] = 100.0 * (1.0 - st["area_normalised"] / a0)
                        if factor != "dynamic" and level == 0.0:
                            zero_area[axis] = st["area_normalised"]
                        if factor != "dynamic" and axis in zero_area:
                            st["area_ratio_vs_factor_zero"] = st["area_normalised"] / zero_area[axis]
                        entry["regions"][axis] = res
                        entry["stats"][axis] = st
                        print(f"[{factor}] {label} {axis}: area ratio {st['area_ratio_vs_noload']:.3f} "
                              f"ik_inf {st['ik_infeasible_frac']:.2f} drops {st['drop_frac']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
                else:
                    print(f"[{factor}] {label}: INFEASIBLE - {why}", flush=True)
                out["settings"].append(entry)
            if factor == "dynamic":
                out["unperturbed_peak_hand_acc"] = unperturbed_hand_acc(cfg, sorted({s_["level"] for s_ in out["settings"]}))
            with open(RESULTS_DIR / f"region_{factor}{tag}.json", "w") as f:
                json.dump(out, f, indent=1)
            plot_factor(factor, out, noload, RESULTS_DIR / "plots" / f"region_{factor}{tag}.png")
            plot_ratios(factor, out, RESULTS_DIR / "plots" / f"region_{factor}_ratio{tag}.png")
            print(f"wrote results/region_{factor}{tag}.json")


if __name__ == "__main__":
    main()
