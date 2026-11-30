"""Statistics: Wilson score intervals for rates, paired bootstrap for method differences."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float, float]:
    """(p_hat, lo, hi) Wilson score interval for k successes in n trials."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, stat=np.mean, n_boot: int = 10000, conf: float = 0.95,
                     seed: int = 0) -> dict:
    """Bootstrap CI of stat(a) - stat(b) over paired observations (same trial index).

    NaNs are allowed in continuous metrics: pairs with a NaN in either arm are dropped.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_pairs": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.array([stat(a[ix]) - stat(b[ix]) for ix in idx])
    q = (1 - conf) / 2
    return {"diff": float(stat(a) - stat(b)), "lo": float(np.quantile(boots, q)), "hi": float(np.quantile(boots, 1 - q)),
            "n_pairs": int(n), "p_two_sided": float(min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))))}
