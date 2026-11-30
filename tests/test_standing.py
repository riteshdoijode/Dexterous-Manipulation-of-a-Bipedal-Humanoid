"""M2 gate: 10 s double-support standing with the object grasped and held."""
import pytest

from experiments.run_standing import run
from src.common.config import load_config


@pytest.mark.gate
def test_m2_standing_hold_gate():
    met, _ = run(load_config())
    failed = [k for k, v in met["checks"].items() if not v]
    assert met["passed"], f"failed checks: {failed}; metrics: {met}"
