"""Print CV bullets (LaTeX \\item lines) from results/summary.json.

Exits non-zero if any value is missing. A bullet is skipped (with a warning on stderr) if its
effect is not positive: shrink_pct <= 0, or fall_ours_pct >= fall_base_pct.
Usage: uv run python make_bullets.py [path/to/summary.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED = {
    "region": ["factor", "shrink_pct", "setting"],
    "sched": ["margin", "fall_base_pct", "fall_ours_pct", "n_trials", "success_pct", "energy_delta_pct"],
}


def tex(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_", "$": r"\$",
           "{": r"\{", "}": r"\}", "≥": r"$\geq$", "≤": r"$\leq$", "−": "-", "·": r"$\cdot$"}
    return "".join(rep.get(c, c) for c in str(s))


def num(x: float) -> str:
    return f"{x:.1f}"


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent / "results" / "summary.json"
    try:
        S = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        print(f"error: cannot read {path}: {e}", file=sys.stderr)
        return 2
    missing = [f"{sec}.{k}" for sec, keys in REQUIRED.items() for k in keys
               if S.get(sec, {}).get(k) is None or (isinstance(S[sec][k], str) and not S[sec][k].strip())]
    if missing:
        print(f"error: missing values in {path}: {', '.join(missing)}", file=sys.stderr)
        return 1
    r, s = S["region"], S["sched"]
    if r["shrink_pct"] <= 0:
        print(f"warning: skipping region bullet (shrink_pct = {r['shrink_pct']} <= 0)", file=sys.stderr)
    else:
        print(rf"\item Computed COM position--velocity balance regions with and without manipulation loads, "
              rf"showing that {tex(r['factor'])} shrinks the region by {num(r['shrink_pct'])}\% at {tex(r['setting'])}. "
              r"\vspace{-0.05 cm}")
    if s["fall_ours_pct"] >= s["fall_base_pct"]:
        print(f"warning: skipping scheduler bullet (fall_ours_pct = {s['fall_ours_pct']:.1f} >= "
              f"fall_base_pct = {s['fall_base_pct']:.1f})", file=sys.stderr)
    else:
        e = s["energy_delta_pct"]
        print(rf"\item Designed a margin-aware manipulation scheduler that keeps the COM state {tex(s['margin'])} inside the "
              rf"region boundary, cutting fall rate from {num(s['fall_base_pct'])}\% to {num(s['fall_ours_pct'])}\% over "
              rf"{int(s['n_trials'])} push trials per condition, with reorientation success at {num(s['success_pct'])}\% and "
              rf"{num(abs(e))}\% {'more' if e > 0 else 'less'} energy.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
