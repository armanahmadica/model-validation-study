"""Model-free property tests: no-arbitrage bounds, monotonicity,
convexity in strike, degenerate limits, and input validation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from challenger import bsm_price, no_arbitrage_bounds
from conftest import draw_params

FLOAT_SLACK = 1e-12


class TestBounds:
    @pytest.mark.parametrize("params", draw_params(seed=11, n=200))
    def test_no_arbitrage_bounds(self, params):
        price = bsm_price(**params)
        lower, upper = no_arbitrage_bounds(
            params["option_type"], params["s"], params["k"],
            params["t"], params["r"], params["q"],
        )
        assert price >= lower - FLOAT_SLACK * params["s"]
        assert price <= upper + FLOAT_SLACK * params["s"]

    @pytest.mark.parametrize("params", draw_params(seed=12, n=200))
    def test_price_non_negative(self, params):
        assert bsm_price(**params) >= 0.0


class TestMonotonicity:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    @pytest.mark.parametrize("k_over_s", [0.7, 1.0, 1.3])
    def test_increasing_in_vol(self, option_type, k_over_s):
        vols = np.linspace(0.001, 1.5, 120)
        prices = [
            bsm_price(option_type, 100.0, 100.0 * k_over_s, 0.75, v, 0.02, 0.03)
            for v in vols
        ]
        diffs = np.diff(prices)
        assert np.all(diffs >= -FLOAT_SLACK * 100.0)

    @pytest.mark.parametrize("k_over_s", [0.7, 1.0, 1.3])
    def test_call_increasing_in_maturity_zero_yield(self, k_over_s):
        # Guaranteed by theory only for q = 0 calls. European puts, and
        # calls on dividend-paying assets, can legitimately decrease in
        # maturity; the report documents that scope restriction.
        ts = np.linspace(0.01, 5.0, 100)
        prices = [
            bsm_price("call", 100.0, 100.0 * k_over_s, t, 0.25, 0.03, 0.0)
            for t in ts
        ]
        assert np.all(np.diff(prices) >= -FLOAT_SLACK * 100.0)


class TestConvexityInStrike:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    @pytest.mark.parametrize("t,sigma", [(0.1, 0.2), (1.0, 0.4), (5.0, 0.1)])
    def test_butterfly_non_negative(self, option_type, t, sigma):
        strikes = np.linspace(60.0, 150.0, 46)
        prices = np.array([
            bsm_price(option_type, 100.0, k, t, sigma, 0.02, 0.03)
            for k in strikes
        ])
        # Equal spacing: convexity means second differences >= 0.
        second_diff = prices[2:] - 2.0 * prices[1:-1] + prices[:-2]
        assert np.all(second_diff >= -FLOAT_SLACK * 100.0)


class TestDegenerateLimits:
    def test_expiry_is_intrinsic(self):
        assert bsm_price("call", 110.0, 100.0, 0.0, 0.3, 0.02, 0.01) == 10.0
        assert bsm_price("put", 90.0, 100.0, 0.0, 0.3, 0.02, 0.01) == 10.0
        assert bsm_price("call", 90.0, 100.0, 0.0, 0.3, 0.02, 0.01) == 0.0

    def test_zero_vol_is_discounted_forward_intrinsic(self):
        s, k, t, r, q = 100.0, 90.0, 2.0, 0.03, 0.01
        expected = s * math.exp(-q * t) - k * math.exp(-r * t)
        assert bsm_price("call", s, k, t, 0.0, r, q) == pytest.approx(expected, abs=1e-12)
        assert bsm_price("put", s, k, t, 0.0, r, q) == 0.0

    def test_tiny_vol_approaches_zero_vol_limit(self):
        s, k, t, r, q = 100.0, 90.0, 2.0, 0.03, 0.01
        limit = bsm_price("call", s, k, t, 0.0, r, q)
        near = bsm_price("call", s, k, t, 1e-8, r, q)
        assert near == pytest.approx(limit, abs=1e-10)

    def test_negative_rates_supported(self):
        p = bsm_price("put", 100.0, 100.0, 1.0, 0.2, -0.0075, 0.0)
        lower, upper = no_arbitrage_bounds("put", 100.0, 100.0, 1.0, -0.0075, 0.0)
        assert lower - 1e-12 <= p <= upper + 1e-12


class TestInputValidation:
    @pytest.mark.parametrize(
        "bad",
        [
            dict(s=-1.0), dict(s=0.0), dict(k=-5.0), dict(k=0.0),
            dict(sigma=-0.1), dict(s=float("nan")), dict(t=float("inf")),
            dict(sigma=float("nan")),
        ],
    )
    def test_rejects_bad_inputs(self, bad):
        base = dict(option_type="call", s=100.0, k=100.0, t=1.0,
                    sigma=0.2, r=0.02, q=0.0)
        base.update(bad)
        with pytest.raises(ValueError):
            bsm_price(**base)

    def test_rejects_bad_option_type(self):
        with pytest.raises(ValueError):
            bsm_price("straddle", 100.0, 100.0, 1.0, 0.2, 0.02, 0.0)
