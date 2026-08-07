"""Cox-Ross-Rubinstein binomial tree, European exercise.

Tier 1 uses this solely as an internal consistency check: the tree price
must converge to the closed-form BSM price as the step count grows, at
the known O(1/N) rate. American exercise is deliberately not implemented
yet; it is Tier 2 scope.
"""

from __future__ import annotations

import math

from .bsm import OptionType, _as_type, _validate


def crr_european(
    option_type,
    s: float,
    k: float,
    t: float,
    sigma: float,
    r: float,
    q: float,
    steps: int,
) -> float:
    """CRR binomial price of a European option.

    Parameterization: u = exp(sigma sqrt(dt)), d = 1/u,
    p = (exp((r - q) dt) - d) / (u - d), discounting at exp(-r dt).

    Raises ValueError if the risk-neutral probability falls outside
    (0, 1), which happens when |r - q| dt dominates sigma sqrt(dt)
    (too few steps for the given drift and vol). A validator should
    refuse to produce a number in that regime rather than clamp.
    """
    option_type = _as_type(option_type)
    _validate(s, k, t, sigma)
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if t <= 0.0:
        return max(s - k, 0.0) if option_type is OptionType.CALL else max(k - s, 0.0)
    if sigma == 0.0:
        raise ValueError("CRR tree requires sigma > 0; use the closed form for sigma = 0")

    dt = t / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError(
            f"risk-neutral probability {p:.6f} outside (0, 1); "
            f"increase steps (drift dominates volatility at dt = {dt:.6g})"
        )
    disc = math.exp(-r * dt)

    # Terminal payoffs. Node j has j up moves: s * u^j * d^(steps - j).
    log_u = sigma * math.sqrt(dt)
    if option_type is OptionType.CALL:
        values = [
            max(s * math.exp((2 * j - steps) * log_u) - k, 0.0)
            for j in range(steps + 1)
        ]
    else:
        values = [
            max(k - s * math.exp((2 * j - steps) * log_u), 0.0)
            for j in range(steps + 1)
        ]

    for step in range(steps, 0, -1):
        for j in range(step):
            values[j] = disc * ((1.0 - p) * values[j] + p * values[j + 1])
    return values[0]
