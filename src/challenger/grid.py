"""Test grid definition for the validation study.

The grid is defined here, in the library, so scripts and tests share a
single source of truth. Tenors are whole calendar days so that ACT/365F
year fractions are exact for both the challenger and the date-based
vendor benchmark: no rounding slippage can masquerade as model error.

Core grid: 5,040 points spanning moneyness 0.70 to 1.30, tenors 1 week
to 5 years, vols 5 to 80 percent, rates including negative, and three
dividend yields, for calls and puts.

Stress grid: 58 additional benchmark-feasible points covering ultra
short expiry, deep ITM and OTM wings, very low and very high vol, and
an extreme negative-rate / high-yield corner.
"""

from __future__ import annotations

import datetime as dt
from itertools import product

VALUE_DATE = dt.date(2026, 8, 4)
SPOT = 100.0

# (calendar days, label)
CORE_TENORS = [(7, "1W"), (30, "1M"), (91, "3M"), (365, "1Y"), (730, "2Y"), (1825, "5Y")]
CORE_MONEYNESS = [0.70, 0.85, 0.95, 1.00, 1.05, 1.15, 1.30]  # K / S
CORE_VOLS = [0.05, 0.10, 0.20, 0.40, 0.80]
CORE_RATES = [-0.01, 0.00, 0.025, 0.05]   # continuously compounded
CORE_YIELDS = [0.00, 0.02, 0.06]          # continuously compounded
OPTION_TYPES = ["call", "put"]

TENOR_LABELS = {days: label for days, label in CORE_TENORS}


def _point(idx: int, set_name: str, option_type: str, moneyness: float,
           days: int, sigma: float, r: float, q: float) -> dict:
    prefix = "CORE" if set_name == "core" else "STR"
    return {
        "trade_id": f"{prefix}-{idx:05d}",
        "set": set_name,
        "option_type": option_type,
        "s": SPOT,
        "k": round(SPOT * moneyness, 10),
        "moneyness": moneyness,
        "tenor_days": days,
        "tenor_label": TENOR_LABELS.get(days, f"{days}D"),
        "t": days / 365.0,
        "sigma": sigma,
        "r": r,
        "q": q,
    }


def build_core_grid() -> "list[dict]":
    points = []
    combos = product(OPTION_TYPES, CORE_MONEYNESS, CORE_TENORS, CORE_VOLS,
                     CORE_RATES, CORE_YIELDS)
    for i, (ot, m, (days, _), sigma, r, q) in enumerate(combos, start=1):
        points.append(_point(i, "core", ot, m, days, sigma, r, q))
    return points


def build_stress_grid() -> "list[dict]":
    specs = []
    # S1: ultra-short expiry, one calendar day.
    for ot, m in product(OPTION_TYPES, [0.95, 1.00, 1.05]):
        specs.append((ot, m, 1, 0.20, 0.02, 0.00))
    # S2: deep ITM and OTM wings.
    for ot, m, days in product(OPTION_TYPES, [0.20, 0.50, 2.00, 5.00], [91, 730]):
        specs.append((ot, m, days, 0.20, 0.025, 0.02))
    # S3: very low volatility.
    for ot, sigma, m in product(OPTION_TYPES, [0.001, 0.01], [0.95, 1.00, 1.05]):
        specs.append((ot, m, 365, sigma, 0.025, 0.02))
    # S4: very high volatility.
    for ot, sigma, m in product(OPTION_TYPES, [1.50, 3.00], [0.70, 1.00, 1.30]):
        specs.append((ot, m, 365, sigma, 0.025, 0.00))
    # S5: extreme negative rate with a high dividend yield.
    for ot, m, days in product(OPTION_TYPES, [0.85, 1.00, 1.15], [365, 1825]):
        specs.append((ot, m, days, 0.20, -0.02, 0.08))
    return [
        _point(i, "stress", ot, m, days, sigma, r, q)
        for i, (ot, m, days, sigma, r, q) in enumerate(specs, start=1)
    ]


def build_full_grid() -> "list[dict]":
    return build_core_grid() + build_stress_grid()
