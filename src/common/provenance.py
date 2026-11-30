"""Provenance block attached to every result file."""
from __future__ import annotations

import datetime as _dt
import platform
import subprocess
import sys
from importlib import metadata
from typing import Any

from src.common.config import REPO_ROOT, config_hash

TRACKED_PACKAGES = (
    "mujoco",
    "mujoco-menagerie",
    "mink",
    "qpsolvers",
    "proxsuite",
    "daqp",
    "numpy",
    "scipy",
    "matplotlib",
    "pyyaml",
)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_commit() -> str | None:
    return _git("rev-parse", "HEAD")


def git_dirty() -> bool | None:
    status = _git("status", "--porcelain", "--untracked-files=no")
    if status is None:
        return None
    return len(status) > 0


def package_versions() -> dict[str, str]:
    out = {}
    for p in TRACKED_PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not-installed"
    out["python"] = sys.version.split()[0]
    return out


def menagerie_info() -> dict[str, Any]:
    try:
        import mujoco_menagerie as mm

        r = mm.get("unitree_g1")
        return {"unitree_g1_oid": r.oid}
    except Exception as e:  # pragma: no cover - informational only
        return {"error": repr(e)}


def provenance(cfg: dict[str, Any], seeds: dict[str, Any] | None = None, extra: dict | None = None) -> dict[str, Any]:
    block = {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "versions": package_versions(),
        "menagerie": menagerie_info(),
        "platform": f"{platform.system()} {platform.machine()}",
        "config_hash": config_hash(cfg),
        "seeds": seeds or {},
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
    }
    if extra:
        block.update(extra)
    return block
