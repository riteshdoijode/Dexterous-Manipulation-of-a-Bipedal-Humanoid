"""M0: environment smoke tests (imports, pinned versions, provenance)."""
from importlib import metadata

import tomllib

from src.common.config import REPO_ROOT, config_hash
from src.common.provenance import provenance


def _pins():
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    return dict(d.split("==") for d in deps)


def test_pinned_versions_installed():
    for name, ver in _pins().items():
        assert metadata.version(name) == ver, name


def test_core_imports():
    import mink  # noqa: F401
    import mujoco
    import mujoco_menagerie as mm
    import qpsolvers

    assert "proxqp" in qpsolvers.available_solvers
    assert "unitree_g1" in mm.names()
    assert hasattr(mujoco, "mj_jacDot")


def test_provenance_block():
    p = provenance({"a": 1}, seeds={"x": [1, 2]})
    for k in ("git_commit", "git_dirty", "versions", "config_hash", "seeds"):
        assert k in p
    assert p["config_hash"] == config_hash({"a": 1})
    assert p["versions"]["mujoco"] == _pins()["mujoco"]
