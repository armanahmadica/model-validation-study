"""Convention mapping utilities for the challenger-versus-benchmark
comparison: day counts and rate compounding conversions.

The challenger prices with continuously compounded rates and ACT/365F
year fractions. FINCAD Analytics Suite Excel functions take calendar
dates and, depending on the function, annually compounded rates. Every
conversion used to map between the two worlds lives here so it can be
reviewed and unit tested in one place.
"""

from __future__ import annotations

import datetime as dt
import math

DAYS_PER_YEAR_ACT365 = 365.0


def year_fraction_act365(start: dt.date, end: dt.date) -> float:
    """ACT/365 Fixed year fraction between two dates."""
    return (end - start).days / DAYS_PER_YEAR_ACT365


def expiry_from_tenor_days(value_date: dt.date, days: int) -> dt.date:
    """Expiry date a whole number of calendar days after the value date.

    Tenors in the study are defined in whole days so that the ACT/365F
    year fraction reproduces the grid maturity exactly, with no rounding
    slippage between the challenger and a date-based benchmark.
    """
    return value_date + dt.timedelta(days=days)


def continuous_to_annual(r_cont: float) -> float:
    """Continuously compounded zero rate to annually compounded."""
    return math.exp(r_cont) - 1.0


def annual_to_continuous(r_annual: float) -> float:
    """Annually compounded zero rate to continuously compounded."""
    if r_annual <= -1.0:
        raise ValueError(f"annually compounded rate must exceed -100 percent, got {r_annual}")
    return math.log(1.0 + r_annual)
