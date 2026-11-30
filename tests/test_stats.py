"""Statistics helpers."""
import numpy as np
import pytest

from src.common.stats import paired_bootstrap, wilson


def test_wilson_known_values():
    # n=100, k=0: Wilson 95% upper bound = z^2/(n+z^2) = 3.8415/103.8415
    p, lo, hi = wilson(0, 100)
    assert p == 0 and lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(3.8415 / 103.8415, rel=1e-3)
    p, lo, hi = wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    b = rng.normal(0, 1, 200)
    a = b + 0.5
    r = paired_bootstrap(a, b, n_boot=2000)
    assert r["diff"] == pytest.approx(0.5) and r["lo"] == pytest.approx(0.5) and r["n_pairs"] == 200
    r2 = paired_bootstrap(rng.normal(0, 1, 200), rng.normal(0, 1, 200), n_boot=2000)
    assert r2["lo"] < r2["diff"] < r2["hi"]
