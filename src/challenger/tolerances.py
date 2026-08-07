"""Pre-registered tolerance thresholds and pass/warn/fail classification
for the challenger-versus-benchmark comparison.

These thresholds were fixed and documented in docs/tolerance_memo.md
BEFORE any benchmark results were received, following the effective
challenge principle in SR 11-7 and OSFI E-23: acceptance criteria are
set in advance so that they cannot drift to fit the observed errors.

Two layers:
    1. Materiality layer (drives PASS / WARN / FAIL): thresholds sized
       to economic significance for a desk-sized position, expressed in
       basis points of spot for price-like quantities and in absolute or
       relative terms for Greeks.
    2. Precision layer (reported, does not drive ratings): both engines
       implement the same closed form in double precision, so agreement
       far tighter than the materiality thresholds is expected when
       conventions are correctly mapped. Points passing on materiality
       but exceeding the precision watermark are counted and diagnosed
       in the report as convention or implementation differences.

Zones: liquid points (0.90 <= K/S <= 1.10 and T <= 2y) carry tighter
Greek tolerances than wing and stress points, where Greeks are tiny,
ill-conditioned, or both.
"""

from __future__ import annotations

from dataclasses import dataclass

BP = 1e-4  # one basis point as a decimal fraction of spot


@dataclass(frozen=True)
class Tolerance:
    """PASS if err <= pass_threshold, WARN if err <= warn_threshold,
    FAIL otherwise. The error measure per metric is defined in
    classify_error below."""

    metric: str
    pass_threshold: float
    warn_threshold: float
    error_basis: str  # description of the error measure, for reporting


# Materiality thresholds, liquid zone.
LIQUID = {
    # Absolute price error as a fraction of spot. 0.1 bp of spot is far
    # inside any equity option bid-ask spread; 1 bp is the outer bound
    # of economic irrelevance for valuation use.
    "price": Tolerance("price", 0.1 * BP, 1.0 * BP, "abs error / spot"),
    # Delta is bounded in [-1, 1]. 1e-4 of delta on a 1mm-share-equivalent
    # position is a 100 share hedge slip, immaterial; 1e-3 begins to matter.
    "delta": Tolerance("delta", 1e-4, 1e-3, "abs error"),
    # Gamma compared as dollar gamma per 1 percent spot move:
    # 0.5 * gamma * (0.01 s)^2, in bp of spot.
    "gamma": Tolerance("gamma", 0.1 * BP, 1.0 * BP, "abs dollar-gamma(1pct) / spot"),
    # Vega per vol point (vega / 100), in bp of spot.
    "vega": Tolerance("vega", 0.1 * BP, 1.0 * BP, "abs vega-per-volpoint / spot"),
    # Theta per calendar day (theta / 365), in bp of spot.
    "theta": Tolerance("theta", 0.1 * BP, 1.0 * BP, "abs theta-per-day / spot"),
    # Rho per 1 percentage point of rate (rho / 100), in bp of spot.
    "rho": Tolerance("rho", 0.1 * BP, 1.0 * BP, "abs rho-per-pct / spot"),
    # Implied vol recovered from the benchmark price versus input vol,
    # in absolute vol points (0.0001 = 1 bp of vol).
    "implied_vol": Tolerance("implied_vol", 1e-6, 1e-4, "abs error in vol units"),
}

# Materiality thresholds, wing/stress zone: Greek tolerances relax by
# 10x, price tolerance stays (price materiality does not depend on
# where the point sits).
WINGS = {
    "price": LIQUID["price"],
    "delta": Tolerance("delta", 1e-3, 1e-2, "abs error"),
    "gamma": Tolerance("gamma", 1.0 * BP, 10.0 * BP, "abs dollar-gamma(1pct) / spot"),
    "vega": Tolerance("vega", 1.0 * BP, 10.0 * BP, "abs vega-per-volpoint / spot"),
    "theta": Tolerance("theta", 1.0 * BP, 10.0 * BP, "abs theta-per-day / spot"),
    "rho": Tolerance("rho", 1.0 * BP, 10.0 * BP, "abs rho-per-pct / spot"),
    "implied_vol": Tolerance("implied_vol", 1e-5, 1e-3, "abs error in vol units"),
}

# Precision watermark: closed form versus closed form in double
# precision should agree to near machine accuracy. Exceeding this
# never fails a point on its own but is counted and root-caused.
PRECISION_WATERMARK_PRICE = 1e-9  # as fraction of spot
PRECISION_WATERMARK_GREEK = 1e-8  # absolute, on the per-unit measures above


def is_liquid_zone(moneyness_k_over_s: float, t_years: float) -> bool:
    return 0.90 <= moneyness_k_over_s <= 1.10 and t_years <= 2.0


def classify(err: float, tol: Tolerance) -> str:
    if err <= tol.pass_threshold:
        return "PASS"
    if err <= tol.warn_threshold:
        return "WARN"
    return "FAIL"


def classify_error(
    metric: str,
    challenger: float,
    benchmark: float,
    spot: float,
    moneyness_k_over_s: float,
    t_years: float,
) -> "tuple[float, str]":
    """Return (error measure, classification) for one metric at one
    grid point. Inputs are in challenger conventions: theta per year,
    vega and rho per unit. Scaling to per-day / per-point happens here
    so the tolerance definitions above stay in one place."""
    zone = LIQUID if is_liquid_zone(moneyness_k_over_s, t_years) else WINGS
    tol = zone[metric]
    diff = challenger - benchmark
    if metric == "price":
        err = abs(diff) / spot
    elif metric == "delta":
        err = abs(diff)
    elif metric == "gamma":
        err = abs(0.5 * diff * (0.01 * spot) ** 2) / spot
    elif metric == "vega":
        err = abs(diff / 100.0) / spot
    elif metric == "theta":
        err = abs(diff / 365.0) / spot
    elif metric == "rho":
        err = abs(diff / 100.0) / spot
    elif metric == "implied_vol":
        err = abs(diff)
    else:
        raise ValueError(f"unknown metric {metric!r}")
    return err, classify(err, tol)
