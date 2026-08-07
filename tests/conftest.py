"""Shared helpers for the challenger test suite. Seeded draws only:
every test is reproducible run to run."""

from __future__ import annotations

import numpy as np


def draw_params(seed: int, n: int, moderate: bool = False):
    """Seeded random option parameter draws.

    moderate=True restricts to a well-conditioned region (used by the
    finite-difference Greek tests, where extreme wings are exercised by
    dedicated limit tests instead).
    """
    rng = np.random.default_rng(seed)
    s = np.full(n, 100.0)
    if moderate:
        k = s * rng.uniform(0.7, 1.4, n)
        t = rng.uniform(0.05, 5.0, n)
        sigma = rng.uniform(0.05, 0.8, n)
    else:
        k = s * rng.uniform(0.4, 2.5, n)
        t = rng.uniform(0.02, 5.0, n)
        sigma = rng.uniform(0.02, 1.5, n)
    r = rng.uniform(-0.02, 0.06, n)
    q = rng.uniform(0.0, 0.08, n)
    types = np.where(rng.uniform(size=n) < 0.5, "call", "put")
    return [
        dict(option_type=str(types[i]), s=float(s[i]), k=float(k[i]),
             t=float(t[i]), sigma=float(sigma[i]), r=float(r[i]), q=float(q[i]))
        for i in range(n)
    ]
