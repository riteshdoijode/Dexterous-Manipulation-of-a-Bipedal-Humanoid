"""Margin-aware scheduler logic (with a stub region lookup)."""
import numpy as np

from src.sched import margin as M


class StubLookup:
    s_levels = [0.05, 0.25, 0.5, 0.75, 1.0]

    def __init__(self, fn):
        self.fn = fn

    def margin(self, dxy, vxy, s, p):
        return self.fn(s)


import pytest


@pytest.fixture(autouse=True)
def _stub_state(monkeypatch):
    monkeypatch.setattr(M, "com_state", lambda ep: (np.zeros(2), np.zeros(2)))  # state irrelevant for the stub


def _sched(fn, d_min=0.3):
    return M.MarginScheduler(StubLookup(fn), d_min=d_min, hysteresis=0.05, period_steps=1, s_min=0.05)


def test_picks_fastest_safe_level():
    sc = _sched(lambda s: 1.0 - s)          # margin decreases with speed
    assert sc(None, 0.0, 0.0) == 0.5         # 1 - 0.5 = 0.5 >= 0.3 ; 1 - 0.75 = 0.25 < 0.3


def test_floor_and_ceiling():
    assert _sched(lambda s: -1.0)(None, 0.0, 0.0) == 0.05
    assert _sched(lambda s: 2.0)(None, 0.0, 0.0) == 1.0


def test_hysteresis_on_speed_up():
    level = {"m": 0.29}
    sc = _sched(lambda s: level["m"] if s > 0.25 else 1.0)
    assert sc(None, 0.0, 0.0) == 0.25
    level["m"] = 0.32                         # above d_min but below d_min + hysteresis
    assert sc(None, 0.0, 0.0) == 0.25
    level["m"] = 0.40
    assert sc(None, 0.0, 0.0) == 1.0
