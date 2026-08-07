"""Closed-form Black-Scholes-Merton pricing and analytic Greeks.

Challenger implementation for the independent model validation study.
Written from scratch: no pricing libraries. Only the Python standard
library is used in this module.

Conventions (documented here once, referenced by the validation report):
    - Risk-free rate r and dividend yield q are continuously compounded,
      expressed as decimals per annum (0.05 means 5 percent).
    - Time to expiry t is in years. When derived from calendar dates the
      study uses ACT/365 Fixed (days / 365).
    - sigma is the annualized lognormal volatility, as a decimal.
    - theta is dV/d(calendar time) = -dV/dT, per YEAR. Divide by 365
      for a per-calendar-day theta.
    - vega is dV/d(sigma) per unit of sigma (1.00 = 100 vol points).
      Divide by 100 for the per-vol-point convention.
    - rho is dV/dr per unit of r. Divide by 100 for per-percentage-point.

Degenerate cases are priced as their deterministic limits:
    - t <= 0: intrinsic value; delta is the exercise indicator; gamma,
      vega, theta, rho are reported as 0 (limits where finite; the
      at-the-money gamma spike at expiry is reported as 0 and this
      convention is stated in the validation report).
    - sigma <= 0 with t > 0: discounted forward intrinsic value with
      indicator-based delta, rho and theta limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

SQRT_2PI = math.sqrt(2.0 * math.pi)


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


def norm_pdf(x: float) -> float:
    """Standard normal density."""
    return math.exp(-0.5 * x * x) / SQRT_2PI


def norm_cdf(x: float) -> float:
    """Standard normal CDF via erfc for full double-precision accuracy
    in the deep tails (erfc avoids the catastrophic cancellation that
    0.5 * (1 + erf(x)) suffers for large negative x)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@dataclass(frozen=True)
class BsmResult:
    """Price and analytic Greeks of a European option under BSM."""

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _validate(s: float, k: float, t: float, sigma: float) -> None:
    if not (s > 0.0) or math.isnan(s) or math.isinf(s):
        raise ValueError(f"spot must be a positive finite number, got {s}")
    if not (k > 0.0) or math.isnan(k) or math.isinf(k):
        raise ValueError(f"strike must be a positive finite number, got {k}")
    if math.isnan(t) or math.isinf(t):
        raise ValueError(f"time to expiry must be finite, got {t}")
    if sigma < 0.0 or math.isnan(sigma) or math.isinf(sigma):
        raise ValueError(f"volatility must be finite and non-negative, got {sigma}")


def _as_type(option_type) -> OptionType:
    if isinstance(option_type, OptionType):
        return option_type
    return OptionType(str(option_type).lower())


def d1_d2(s: float, k: float, t: float, sigma: float, r: float, q: float):
    """The d1 and d2 arguments of the BSM formula. Requires t > 0, sigma > 0."""
    sig_sqrt_t = sigma * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / sig_sqrt_t
    return d1, d1 - sig_sqrt_t


def _expiry_result(option_type: OptionType, s: float, k: float) -> BsmResult:
    """Value and Greek limits at expiry (t <= 0)."""
    if option_type is OptionType.CALL:
        price = max(s - k, 0.0)
        delta = 1.0 if s > k else (0.5 if s == k else 0.0)
    else:
        price = max(k - s, 0.0)
        delta = -1.0 if s < k else (-0.5 if s == k else 0.0)
    return BsmResult(price=price, delta=delta, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)


def _deterministic_result(
    option_type: OptionType, s: float, k: float, t: float, r: float, q: float
) -> BsmResult:
    """sigma == 0 limit with t > 0: the terminal spot is the forward with
    certainty, so the option is worth its discounted forward intrinsic."""
    df_r = math.exp(-r * t)
    df_q = math.exp(-q * t)
    fwd = s * df_q / df_r  # forward price s * exp((r - q) t)
    if option_type is OptionType.CALL:
        itm = 1.0 if fwd > k else (0.5 if fwd == k else 0.0)
        price = max(s * df_q - k * df_r, 0.0)
        delta = df_q * itm
        theta = q * s * df_q * itm - r * k * df_r * itm
        rho = k * t * df_r * itm
    else:
        itm = 1.0 if fwd < k else (0.5 if fwd == k else 0.0)
        price = max(k * df_r - s * df_q, 0.0)
        delta = -df_q * itm
        theta = -q * s * df_q * itm + r * k * df_r * itm
        rho = -k * t * df_r * itm
    return BsmResult(price=price, delta=delta, gamma=0.0, vega=0.0, theta=theta, rho=rho)


def bsm_greeks(
    option_type,
    s: float,
    k: float,
    t: float,
    sigma: float,
    r: float,
    q: float,
) -> BsmResult:
    """Price and all analytic Greeks of a European option under BSM with
    a continuous dividend yield.

    Parameters
    ----------
    option_type : OptionType or str, "call" or "put"
    s : spot price (> 0)
    k : strike (> 0)
    t : time to expiry in years (ACT/365F when derived from dates)
    sigma : annualized lognormal volatility, >= 0
    r : continuously compounded risk-free rate (may be negative)
    q : continuously compounded dividend yield (may be negative)
    """
    option_type = _as_type(option_type)
    _validate(s, k, t, sigma)

    if t <= 0.0:
        return _expiry_result(option_type, s, k)
    if sigma == 0.0:
        return _deterministic_result(option_type, s, k, t, r, q)

    sqrt_t = math.sqrt(t)
    df_r = math.exp(-r * t)
    df_q = math.exp(-q * t)
    d1, d2 = d1_d2(s, k, t, sigma, r, q)
    pdf_d1 = norm_pdf(d1)

    gamma = df_q * pdf_d1 / (s * sigma * sqrt_t)
    vega = s * df_q * pdf_d1 * sqrt_t
    common_theta = -s * df_q * pdf_d1 * sigma / (2.0 * sqrt_t)

    if option_type is OptionType.CALL:
        nd1, nd2 = norm_cdf(d1), norm_cdf(d2)
        price = s * df_q * nd1 - k * df_r * nd2
        delta = df_q * nd1
        theta = common_theta + q * s * df_q * nd1 - r * k * df_r * nd2
        rho = k * t * df_r * nd2
    else:
        nmd1, nmd2 = norm_cdf(-d1), norm_cdf(-d2)
        price = k * df_r * nmd2 - s * df_q * nmd1
        delta = -df_q * nmd1
        theta = common_theta - q * s * df_q * nmd1 + r * k * df_r * nmd2
        rho = -k * t * df_r * nmd2

    return BsmResult(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def bsm_price(
    option_type,
    s: float,
    k: float,
    t: float,
    sigma: float,
    r: float,
    q: float,
) -> float:
    """Price only. Same conventions as bsm_greeks."""
    option_type = _as_type(option_type)
    _validate(s, k, t, sigma)

    if t <= 0.0:
        return _expiry_result(option_type, s, k).price
    if sigma == 0.0:
        return _deterministic_result(option_type, s, k, t, r, q).price

    df_r = math.exp(-r * t)
    df_q = math.exp(-q * t)
    d1, d2 = d1_d2(s, k, t, sigma, r, q)
    if option_type is OptionType.CALL:
        return s * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2)
    return k * df_r * norm_cdf(-d2) - s * df_q * norm_cdf(-d1)


def no_arbitrage_bounds(
    option_type, s: float, k: float, t: float, r: float, q: float
):
    """Model-free lower and upper bounds for a European option with a
    continuous dividend yield:

        call:  max(0, s e^{-qt} - k e^{-rt}) <= C <= s e^{-qt}
        put:   max(0, k e^{-rt} - s e^{-qt}) <= P <= k e^{-rt}
    """
    option_type = _as_type(option_type)
    df_r = math.exp(-r * t) if t > 0 else 1.0
    df_q = math.exp(-q * t) if t > 0 else 1.0
    if option_type is OptionType.CALL:
        return max(0.0, s * df_q - k * df_r), s * df_q
    return max(0.0, k * df_r - s * df_q), k * df_r


def put_call_parity_residual(
    call_price: float,
    put_price: float,
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
) -> float:
    """C - P - (s e^{-qt} - k e^{-rt}). Zero for arbitrage-free European
    prices with matching inputs."""
    return call_price - put_price - (s * math.exp(-q * t) - k * math.exp(-r * t))
