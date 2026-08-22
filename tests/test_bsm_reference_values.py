"""Reference-value tests for the closed-form BSM implementation.

Two independent lines of evidence:
1. Published textbook values (Hull; Haug) at their printed precision.
2. Direct numerical integration of the discounted risk-neutral payoff
   expectation, split at the payoff kink so the integrand is smooth.
   This does not reuse any of the closed-form machinery beyond the
   lognormal terminal distribution itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from challenger import bsm_price, put_call_parity_residual
from conftest import draw_params


def quadrature_price(option_type: str, s, k, t, sigma, r, q, n=400_001) -> float:
    """Discounted expectation of the payoff under the risk-neutral
    lognormal law, by trapezoidal integration in the standard normal
    variable z, integrating only over the in-the-money region so the
    integrand has no kink."""
    sig_sqrt_t = sigma * math.sqrt(t)
    fwd = s * math.exp((r - q) * t)
    # S_T = fwd * exp(sig_sqrt_t * z - 0.5 * sig_sqrt_t^2); S_T = k at z_star.
    z_star = (math.log(k / fwd) + 0.5 * sig_sqrt_t**2) / sig_sqrt_t
    width = 14.0
    if option_type == "call":
        lo, hi = z_star, max(z_star, sig_sqrt_t) + width
    else:
        lo, hi = min(z_star, sig_sqrt_t) - width, z_star
    z = np.linspace(lo, hi, n)
    st = fwd * np.exp(sig_sqrt_t * z - 0.5 * sig_sqrt_t**2)
    payoff = (st - k) if option_type == "call" else (k - st)
    integrand = payoff * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return math.exp(-r * t) * float(np.trapezoid(integrand, z))


class TestPublishedValues:
    def test_hull_call_no_dividend(self):
        # Hull, Options Futures and Other Derivatives: S=42, K=40,
        # r=10 pct, sigma=20 pct, T=0.5. Printed c=4.76, p=0.81.
        c = bsm_price("call", 42.0, 40.0, 0.5, 0.20, 0.10, 0.0)
        p = bsm_price("put", 42.0, 40.0, 0.5, 0.20, 0.10, 0.0)
        assert c == pytest.approx(4.76, abs=5e-3)
        assert p == pytest.approx(0.81, abs=5e-3)

    def test_haug_generalized_put_with_yield(self):
        # Haug, Complete Guide to Option Pricing Formulas, generalized
        # BSM example: S=100, K=95, T=0.5, r=10 pct, b=5 pct (so q=5 pct),
        # sigma=20 pct. Printed p=2.4648.
        p = bsm_price("put", 100.0, 95.0, 0.5, 0.20, 0.10, 0.05)
        assert p == pytest.approx(2.4648, abs=1e-3)


class TestQuadratureAgreement:
    @pytest.mark.parametrize("params", draw_params(seed=20260804, n=25))
    def test_matches_numerical_integration(self, params):
        analytic = bsm_price(**params)
        numeric = quadrature_price(**params)
        assert analytic == pytest.approx(numeric, abs=1e-7 * params["s"])


class TestParity:
    @pytest.mark.parametrize("params", draw_params(seed=7, n=50))
    def test_put_call_parity(self, params):
        common = {kk: vv for kk, vv in params.items() if kk != "option_type"}
        c = bsm_price("call", **common)
        p = bsm_price("put", **common)
        res = put_call_parity_residual(
            c, p, common["s"], common["k"], common["t"], common["r"], common["q"]
        )
        assert abs(res) <= 1e-12 * common["s"]
