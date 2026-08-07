"""Implied volatility solver: safeguarded Newton with a maintained
bisection bracket. Written from scratch, no root-finding libraries.

Design notes for the validation report:
    - The solver first checks the model-free no-arbitrage bounds. Prices
      outside the bounds are rejected with an explicit status rather than
      returning a spurious volatility.
    - Newton steps use the analytic vega. Any step that would leave the
      current bracket, or a step at a point where vega is numerically
      zero (deep in or out of the money), falls back to bisection, so
      convergence is guaranteed for any attainable price.
    - The result carries diagnostics (status, iterations, achieved price
      error, vega at the solution). A tiny vega at the solution means the
      price carries almost no information about volatility; the study
      flags those points as ill-conditioned rather than calling the
      recovered volatility reliable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .bsm import OptionType, _as_type, _validate, bsm_price, bsm_greeks, no_arbitrage_bounds

# Volatility bracket. 1000 percent annualized vol is far beyond any
# quoted market; prices needing more are treated as effectively at the
# upper price bound.
VOL_FLOOR = 1e-9
VOL_CAP = 10.0


@dataclass(frozen=True)
class ImpliedVolResult:
    vol: float            # implied volatility, NaN when status is not solvable
    converged: bool
    status: str           # "converged", "expired", "below_intrinsic",
                          # "above_upper_bound", "vol_above_cap", "max_iterations"
    iterations: int
    price_error: float    # model(vol) - target at the returned vol, NaN if unsolved
    vega: float           # analytic vega at the returned vol, NaN if unsolved


def _result_unsolved(status: str, iterations: int = 0) -> ImpliedVolResult:
    nan = float("nan")
    return ImpliedVolResult(
        vol=nan, converged=False, status=status, iterations=iterations,
        price_error=nan, vega=nan,
    )


def implied_vol(
    option_type,
    price: float,
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    max_iter: int = 100,
    price_tol_scale: float = 1e-12,
) -> ImpliedVolResult:
    """Solve bsm_price(option_type, s, k, t, sigma, r, q) = price for sigma.

    price_tol_scale sets the absolute price convergence tolerance as a
    multiple of spot: tol = price_tol_scale * max(1, s). The default
    corresponds to far below one hundredth of a basis point of spot.
    """
    option_type = _as_type(option_type)
    _validate(s, k, t, 0.0)
    if math.isnan(price) or math.isinf(price):
        raise ValueError(f"target price must be finite, got {price}")

    if t <= 0.0:
        return _result_unsolved("expired")

    lower, upper = no_arbitrage_bounds(option_type, s, k, t, r, q)
    price_tol = price_tol_scale * max(1.0, s)
    if price < lower - price_tol:
        return _result_unsolved("below_intrinsic")
    if price > upper + price_tol:
        return _result_unsolved("above_upper_bound")

    target = price

    def f(sig: float) -> float:
        return bsm_price(option_type, s, k, t, sig, r, q) - target

    # Establish the bracket [a, b] with f(a) <= 0 <= f(b). Price is
    # non-decreasing in vol, so f(VOL_FLOOR) <= 0 up to rounding.
    a, b = VOL_FLOOR, 1.0
    fb = f(b)
    while fb < 0.0 and b < VOL_CAP:
        b = min(2.0 * b, VOL_CAP)
        fb = f(b)
    if fb < -price_tol:
        # Even 1000 percent vol cannot reach the target price.
        return _result_unsolved("vol_above_cap")

    # Initial guess: Brenner-Subrahmanyam style seed from the ATM
    # approximation price ~ 0.4 * s * e^{-qt} * sigma * sqrt(t),
    # clipped into the bracket.
    seed = math.sqrt(2.0 * math.pi / t) * target / (s * math.exp(-q * t))
    x = min(max(seed, 0.05), b - 1e-12)
    x = max(x, a)

    iterations = 0
    for iterations in range(1, max_iter + 1):
        res = bsm_greeks(option_type, s, k, t, x, r, q)
        fx = res.price - target
        # Maintain the bracket.
        if fx > 0.0:
            b = x
        else:
            a = x
        if abs(fx) <= price_tol:
            return ImpliedVolResult(
                vol=x, converged=True, status="converged",
                iterations=iterations, price_error=fx, vega=res.vega,
            )
        # Newton step when usable and inside the bracket, else bisection.
        x_new = None
        if res.vega > 1e-300:
            candidate = x - fx / res.vega
            if a < candidate < b:
                x_new = candidate
        if x_new is None:
            x_new = 0.5 * (a + b)
        if b - a <= 1e-12 * max(1.0, x):
            # Bracket exhausted at double precision. Report the midpoint
            # with the achieved price error; caller decides materiality.
            res_mid = bsm_greeks(option_type, s, k, t, x_new, r, q)
            return ImpliedVolResult(
                vol=x_new, converged=True, status="converged",
                iterations=iterations, price_error=res_mid.price - target,
                vega=res_mid.vega,
            )
        x = x_new

    res = bsm_greeks(option_type, s, k, t, x, r, q)
    return ImpliedVolResult(
        vol=x, converged=False, status="max_iterations",
        iterations=iterations, price_error=res.price - target, vega=res.vega,
    )
