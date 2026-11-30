"""M6: build summary.json, results tables and plots from raw results ONLY.

Inputs: results/raw/heldout_{A,B,C}.jsonl, results/region_{noload,mass,dynamic,extension}.json.
Outputs: results/summary.json, results/results_table.md (also injected into README.md between
<!-- RESULTS:BEGIN --> / <!-- RESULTS:END -->), results/plots/eval_*.png.
Usage: uv run python experiments/summarize.py [--split heldout] [--tag ""]
"""
from __future__ import annotations

import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.config import REPO_ROOT, RESULTS_DIR, load_config  # noqa: E402
from src.common.provenance import provenance  # noqa: E402
from src.common.stats import paired_bootstrap, wilson  # noqa: E402

CAT = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
NAMES = {"A": "A: manipulation-agnostic (s = 1)", "B": "B: fixed slowdown (s = s_B)", "C": "C: margin-aware scheduler"}
FACTOR_NAMES = {"mass": "static object mass", "dynamic": "dynamic manipulation (task speed)", "extension": "arm extension"}
TEXT2, GRAY = "#666666", "#9c9c9c"


def load_raw(split: str, method: str, tag: str = "") -> tuple[dict, list]:
    with open(RESULTS_DIR / "raw" / f"{split}{tag}_{method}.jsonl") as f:
        lines = [json.loads(x) for x in f]
    return lines[0], lines[1:]


def key(r):
    return (r["seed"], r["cond"])


def rate(rows, field):
    k = int(sum(bool(r[field]) for r in rows))
    p, lo, hi = wilson(k, len(rows))
    return {"k": k, "n": len(rows), "rate": p, "ci95": [lo, hi]}


def cont(rows, field):
    x = [r[field] for r in rows if r.get(field) is not None]
    return {"mean": float(np.mean(x)) if x else None, "n": len(x)}


def paired(rows_a, rows_b, field, as_float=True):
    ia = {key(r): r for r in rows_a}
    ib = {key(r): r for r in rows_b}
    ks = sorted(set(ia) & set(ib))
    f = (lambda v: float(v) if v is not None else np.nan)
    a = np.array([f(ia[k][field]) for k in ks])
    b = np.array([f(ib[k][field]) for k in ks])
    return paired_bootstrap(a, b, n_boot=10000)


def common_domain_ratio(res: dict, nl: dict) -> float | None:
    """Recoverable coarse-grid cells under load / under no load, counting only cells that are
    IK-feasible in BOTH conditions (separates balance from kinematic-domain effects)."""
    ra, rn = np.asarray(res["grid"]["reason"]), np.asarray(nl["grid"]["reason"])
    ca, cn = np.asarray(res["grid"]["recoverable"], bool), np.asarray(nl["grid"]["recoverable"], bool)
    common = (ra != "ik_infeasible") & (rn != "ik_infeasible")
    den = int(np.sum(cn & common))
    return float(np.sum(ca & common) / den) if den else None


def region_headline() -> dict:
    noload = json.load(open(RESULTS_DIR / "region_noload.json"))
    best = None
    rows = []
    for factor in ("mass", "dynamic", "extension"):
        p = RESULTS_DIR / f"region_{factor}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        for s in d["settings"]:
            if not s["feasible"]:
                rows.append({"factor": factor, "setting": s["setting"], "feasible": False, "reason": s["infeasible_reason"]})
                continue
            for axis, st in s["stats"].items():
                rows.append({"factor": factor, "setting": s["setting"], "axis": axis, "feasible": True,
                             "area_ratio_vs_noload": st["area_ratio_vs_noload"], "shrink_pct": st["shrink_pct_vs_noload"],
                             "common_domain_cell_ratio": common_domain_ratio(s["regions"][axis], noload["axes"][axis]),
                             "ik_infeasible_frac": st["ik_infeasible_frac"], "drop_frac": st["drop_frac"]})
                if best is None or st["shrink_pct_vs_noload"] > best["shrink_pct"]:
                    best = {"factor": FACTOR_NAMES[factor], "shrink_pct": st["shrink_pct_vs_noload"],
                            "setting": f"{s['setting']} ({axis} axis)"}
    return {"headline": best, "all": rows,
            "noload_area": {a: noload["axes"][a]["summary"]["area_normalised"] for a in noload["axes"]}}


def plot_rates(per_cond, conds, field, ylabel, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for j, m in enumerate(("A", "B", "C")):
        if m not in per_cond:
            continue
        xs = np.array(conds) + (j - 1) * 0.25
        r = [per_cond[m][str(c)][field] for c in conds]
        y = [100 * v["rate"] for v in r]
        err = np.clip(np.array([[100 * (v["rate"] - v["ci95"][0]) for v in r], [100 * (v["ci95"][1] - v["rate"]) for v in r]]), 0, None)
        ax.errorbar(xs, y, yerr=err, color=CAT[m], lw=2, marker="o", ms=6, capsize=3, label=NAMES[m])
    ax.set_xlabel("push impulse [N·s] (0 = no push)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-3, 103)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fmt_rate(v):
    return f"{100 * v['rate']:.1f}% [{100 * v['ci95'][0]:.1f}, {100 * v['ci95'][1]:.1f}] (n={v['n']})"


def fmt_diff(d, scale=100.0, unit="pp"):
    return f"{scale * d['diff']:+.1f} {unit} [{scale * d['lo']:+.1f}, {scale * d['hi']:+.1f}]"


def dev_tables() -> str:
    """Development record, generated from the stored JSON files (grasp probes, task study, M3 runs)."""
    L = ["**Grasp feasibility probes** (`experiments/grasp_probe.py`; arm driven kinematically, only hand/object dynamic; "
         "3 masses x 3 contact settings x 2 squeeze levels, plus a weld positive control)\n",
         "| probe | task | non-weld runs dropped | weld control dropped |", "|---|---|---|---|"]
    probes = [("dex3_mujoco4", "Dex3-1, vertical palm, 90° roll"), ("allegro_mujoco4", "Allegro, vertical palm, 90° roll"),
              ("dex3_palmup_yaw45", "Dex3-1, palm-up carry, −45° yaw (adopted)")]
    for f, name in probes:
        p_ = RESULTS_DIR / "grasp_probe" / f"{f}.json"
        if not p_.exists():
            continue
        runs = json.load(open(p_))["runs"]
        nw = [r for r in runs if r["contact_option"] != "weld_control"]
        wc = [r for r in runs if r["contact_option"] == "weld_control"]
        L.append(f"| `{f}` | {name} | {sum(r['dropped'] for r in nw)}/{len(nw)} | {sum(r['dropped'] for r in wc)}/{len(wc)} |")
    ts = RESULTS_DIR / "task_study.json"
    if ts.exists():
        rows = json.load(open(ts))["rows"]
        L += ["\n**Unperturbed task study** (`experiments/task_study.py`, s = 1; used to fix T_nom and the orientation tolerance)\n",
              "| T_nom [s] | object [kg] | completed | fall | drop | orientation error [deg] | peak torque / limit |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["s"] == 1.0:
                L.append(f"| {r['T_nom_s']:g} | {r['mass_kg']:g} | {r['completed']} | {r['fall']} | {r['dropped']} | "
                         f"{r['orient_err_deg']:.1f} | {r['peak_tau_ratio']:.2f} |")
    L += ["\n**M3 no-load region runs** (sanity checks fixed in `configs/region.yaml`; all runs reported)\n",
          "| run | file | sagittal: monotone / contiguous | lateral: monotone / contiguous / symmetry (≤ 0.10) |", "|---|---|---|---|"]
    runs = sorted((RESULTS_DIR / "dev").glob("region_noload_v*.json")) + [RESULTS_DIR / "region_noload.json"]
    for p_ in runs:
        d = json.load(open(p_))
        sa, la = d["axes"]["sagittal"].get("summary"), d["axes"]["lateral"].get("summary")
        if sa is None or la is None:
            continue
        name = p_.stem.replace("region_noload_", "") if p_.parent.name == "dev" else "final (v4)"
        L.append(f"| {name} | `{p_.relative_to(RESULTS_DIR.parent)}` | {sa['monotone_bins_ok']} / {sa['contiguous_column_fraction']:.2f} | "
                 f"{la['monotone_bins_ok']} / {la['contiguous_column_fraction']:.2f} / {la.get('mirror_symdiff', float('nan')):.3f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config()
    raws, prov = {}, {}
    for m in ("A", "B", "C"):
        prov[m], raws[m] = load_raw(args.split, m, args.tag)
    conds = prov["A"]["conditions_Ns"]
    nonzero = [c for c in conds if c > 0]
    per_cond, pooled, diffs = {}, {}, {}
    for m, rows in raws.items():
        per_cond[m] = {}
        for c in conds:
            rc = [r for r in rows if r["impulse_Ns"] == c]
            per_cond[m][str(c)] = {"fall": rate(rc, "fall"), "success": rate(rc, "success"), "dropped": rate(rc, "dropped"),
                                   "energy_J": cont(rc, "energy_J"), "completion_time_s": cont(rc, "completion_time_s"),
                                   "peak_tau_ratio": cont(rc, "peak_tau_ratio"), "min_margin": cont(rc, "min_margin")}
        rp = [r for r in rows if r["impulse_Ns"] > 0]
        ns = sum(r["margin_samples"] for r in rp)
        pooled[m] = {"fall": rate(rp, "fall"), "success": rate(rp, "success"), "dropped": rate(rp, "dropped"),
                     "energy_J": cont(rp, "energy_J"), "completion_time_s": cont(rp, "completion_time_s"),
                     "peak_tau_ratio": cont(rp, "peak_tau_ratio"), "min_margin": cont(rp, "min_margin"),
                     "margin_frac_ge_dmin": (sum(r["margin_samples_ge_threshold"] for r in rp) / ns) if ns else None}
    for base in ("A", "B"):
        for scope, sel in [("pooled", nonzero)] + [(str(c), [c]) for c in conds]:
            ra = [r for r in raws["C"] if r["impulse_Ns"] in sel]
            rb = [r for r in raws[base] if r["impulse_Ns"] in sel]
            diffs[f"C-{base}|{scope}"] = {f: paired(ra, rb, f) for f in ("fall", "success", "energy_J", "completion_time_s")}
    # strongest baseline = lower pooled fall rate (ties -> A)
    base = "A" if pooled["A"]["fall"]["rate"] <= pooled["B"]["fall"]["rate"] else "B"
    eb, ec = pooled[base]["energy_J"]["mean"], pooled["C"]["energy_J"]["mean"]
    d_min = prov["C"]["params"]["d_min"]
    frac = pooled["C"]["margin_frac_ge_dmin"]
    reg = region_headline()
    n_per = len([r for r in raws["A"] if r["impulse_Ns"] == conds[-1]])
    summary = {
        "provenance": {**provenance(cfg, seeds={"calibration": cfg["eval"]["seeds"]["calibration"], "heldout": cfg["eval"]["seeds"]["heldout"]}),
                       "raw_provenance": {m: prov[m]["_provenance"] for m in prov}},
        "region": {"factor": reg["headline"]["factor"], "shrink_pct": reg["headline"]["shrink_pct"], "setting": reg["headline"]["setting"]},
        "sched": {
            "margin": f"at a normalised margin of at least {d_min:g} ({100 * frac:.0f}% of control updates under pushes)",
            "fall_base_pct": 100 * pooled[base]["fall"]["rate"],
            "fall_ours_pct": 100 * pooled["C"]["fall"]["rate"],
            "n_trials": n_per,
            "success_pct": 100 * pooled["C"]["success"]["rate"],
            "energy_delta_pct": 100 * (ec - eb) / eb,
        },
        "details": {"strongest_baseline": base, "conditions_Ns": conds, "pooled_over_Ns": nonzero,
                    "params": prov["C"]["params"], "per_condition": per_cond, "pooled": pooled, "paired_differences": diffs,
                    "regions": reg},
    }
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    # ---------------- tables (generated text; README embeds this between markers)
    L = []
    L.append(f"Held-out seeds {cfg['eval']['seeds']['heldout']['start']}..{cfg['eval']['seeds']['heldout']['start'] + cfg['eval']['seeds']['heldout']['n'] - 1}, "
             f"{n_per} paired trials per condition and method; 95% Wilson CIs for rates, paired bootstrap (10k) for differences. "
             f"Pooled = all nonzero impulses {nonzero} N·s. Parameters: s_B = {prov['B']['params']['s_B']}, d_min = {d_min}.\n")
    L.append("| method | fall rate (pooled) | task success (pooled) | drop (pooled) | energy [J] | completion time [s] | peak torque / limit | min margin |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in ("A", "B", "C"):
        P = pooled[m]
        L.append(f"| {NAMES[m]} | {fmt_rate(P['fall'])} | {fmt_rate(P['success'])} | {fmt_rate(P['dropped'])} | "
                 f"{P['energy_J']['mean']:.2f} | {P['completion_time_s']['mean']:.3f} (n={P['completion_time_s']['n']}) | "
                 f"{P['peak_tau_ratio']['mean']:.2f} | {P['min_margin']['mean']:.2f} |")
    L.append("\n**Fall rate by impulse**\n")
    L.append("| impulse [N·s] | " + " | ".join(NAMES[m] for m in ("A", "B", "C")) + " |")
    L.append("|---|---|---|---|")
    for c in conds:
        L.append(f"| {c:g} | " + " | ".join(fmt_rate(per_cond[m][str(c)]["fall"]) for m in ("A", "B", "C")) + " |")
    L.append("\n**Task success by impulse**\n")
    L.append("| impulse [N·s] | " + " | ".join(NAMES[m] for m in ("A", "B", "C")) + " |")
    L.append("|---|---|---|---|")
    for c in conds:
        L.append(f"| {c:g} | " + " | ".join(fmt_rate(per_cond[m][str(c)]["success"]) for m in ("A", "B", "C")) + " |")
    L.append("\n**Paired differences (C minus baseline), pooled nonzero impulses**\n")
    L.append("| comparison | Δ fall | Δ success | Δ energy [J] | Δ completion time [s] |")
    L.append("|---|---|---|---|---|")
    for b in ("A", "B"):
        dd = diffs[f"C-{b}|pooled"]
        L.append(f"| C − {b} | {fmt_diff(dd['fall'])} | {fmt_diff(dd['success'])} | {fmt_diff(dd['energy_J'], 1, 'J')} | "
                 f"{fmt_diff(dd['completion_time_s'], 1, 's')} |")
    L.append("\n**Balance regions under load**: area of the normalised (δ, v) region relative to no load "
             "(headline measure); in brackets, the IK-infeasible fraction of the grid and the common-domain ratio (recoverable "
             "grid cells counted only where both conditions are IK-feasible)\n")
    L.append("| factor | setting | sagittal | lateral |")
    L.append("|---|---|---|---|")
    seen = {}
    for r in reg["all"]:
        seen.setdefault((r["factor"], r["setting"]), {})[r.get("axis")] = r
    for (fac, st), byax in seen.items():
        if None in byax:
            L.append(f"| {FACTOR_NAMES[fac]} | {st} | infeasible | infeasible |")
            continue
        cell = lambda a: (f"{byax[a]['area_ratio_vs_noload']:.3f} [ik-inf {byax[a]['ik_infeasible_frac']:.2f}; common {byax[a]['common_domain_cell_ratio']:.3f}]"
                          if a in byax else "-")
        L.append(f"| {FACTOR_NAMES[fac]} | {st} | {cell('sagittal')} | {cell('lateral')} |")
    table = "\n".join(L) + "\n"
    (RESULTS_DIR / "results_table.md").write_text(table)
    readme = REPO_ROOT / "README.md"
    if readme.exists():
        s = readme.read_text()
        if "<!-- RESULTS:BEGIN -->" in s:
            s = re.sub(r"<!-- RESULTS:BEGIN -->.*<!-- RESULTS:END -->",
                       lambda _: "<!-- RESULTS:BEGIN -->\n<!-- generated by experiments/summarize.py; do not edit by hand -->\n"
                       + table + "<!-- RESULTS:END -->", s, flags=re.S)
            readme.write_text(s)
    dev = dev_tables()
    (RESULTS_DIR / "development_record.md").write_text(dev)
    if readme.exists():
        s = readme.read_text()
        if "<!-- DEV:BEGIN -->" in s:
            s = re.sub(r"<!-- DEV:BEGIN -->.*<!-- DEV:END -->",
                       lambda _: "<!-- DEV:BEGIN -->\n<!-- generated by experiments/summarize.py; do not edit by hand -->\n"
                       + dev + "<!-- DEV:END -->", s, flags=re.S)
            readme.write_text(s)
    plot_rates(per_cond, conds, "fall", "fall rate [%] (95% Wilson CI)", RESULTS_DIR / "plots" / "eval_fall_rate.png")
    plot_rates(per_cond, conds, "success", "task success [%] (95% Wilson CI)", RESULTS_DIR / "plots" / "eval_success.png")
    print(json.dumps({k: summary[k] for k in ("region", "sched")}, indent=1))


if __name__ == "__main__":
    main()
