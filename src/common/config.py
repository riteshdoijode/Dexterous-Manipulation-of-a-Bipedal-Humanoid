"""Config loading and hashing.

All experiment parameters live in YAML files under ``configs/``. ``load_config()``
returns a dict keyed by file stem (``model``, ``wbc``, ...). ``config_hash()``
is a SHA-256 over a canonical JSON dump of the loaded configs; it is recorded in
every result file and in ``configs/PROTOCOL_LOCK``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"

CONFIG_FILES = ("model", "wbc", "task", "region", "loads", "sched", "eval")


def load_config(names: tuple[str, ...] | None = None, config_dir: Path | None = None) -> dict[str, Any]:
    """Load the named YAML configs (default: every config file that exists)."""
    config_dir = Path(config_dir) if config_dir is not None else CONFIG_DIR
    names = names if names is not None else CONFIG_FILES
    cfg: dict[str, Any] = {}
    for name in names:
        path = config_dir / f"{name}.yaml"
        if not path.exists():
            continue
        with open(path) as f:
            cfg[name] = yaml.safe_load(f) or {}
    return cfg


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(cfg).encode()).hexdigest()


def deep_update(base: dict, override: dict) -> dict:
    """Return a copy of ``base`` with ``override`` merged in recursively."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
