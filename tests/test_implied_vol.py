"""Implied volatility solver tests: round-trip recovery, boundary
rejection, and behaviour on the ill-conditioned cases where implied vol
solvers typically fail."""

from __future__ import annotations

import math

import pytest

from challenger import bsm_price, implied_vol
from conftest import draw_params


class TestRoundTrip:
    @pytest.mark.parametrize("params", draw_params(seed=99, n=200, moderate=True))
    def test_recovers_vol(self, params):
        price = bsm_price(**params)
        res = implied_vol(
            params["option_type"], price, params["s"], params["k"],
            params["t"], params["r"], params["q"],
        )
        assert res.converged, f"failed to converge at {params}: {res.status}"
        assert res.vol == pytest.approx(params["sigma"], abs=1e-8)

    def test_high_vol_recovered(self):
        price = bsm_price("call", 100.0, 100.0, 1.0, 3.0, 0.02, 0.0)
        res = implied_vol("call", price, 100.0, 100.0, 1.0, 0.02, 0.0)
        assert res.converged
        assert res.vol == pytest.approx(3.0, abs=1e-8)

    def test_low_vol_recovered(self):
        price = bsm_price("put", 100.0, 100.0, 0.5, 0.005, 0.01, 0.0)
        res = implied_vol("put", price, 100.0, 100.0, 0.5, 0.01, 0.0)
        assert res.converged
        assert res.vol == pytest.approx(0.005, abs=1e-8)


class TestBoundaryRejection:
    def test_below_intrinsic_rejected(self):
        s, k, t, r, q = 100.0, 80.0, 1.0, 0.03, 0.0
        intrinsic = s * math.exp(-q * t) - k * math.exp(-r * t)
        res = implied_vol("call", intrinsic - 0.01, s, k, t, r, q)
        assert res.status == "below_intrinsic"
        assert math.isnan(res.vol)

    def test_above_upper_bound_rejected(self):
        res = implied_vol("call", 101.0, 100.0, 100.0, 1.0, 0.02, 0.0)
        assert res.status == "above_upper_bound"
        assert math.isnan(res.vol)

    def test_expired_rejected(self):
        res = implied_vol("call", 5.0, 100.0, 100.0, 0.0, 0.02, 0.0)
        assert res.status == "expired"

    def test_negative_price_rejected(self):
        res = implied_vol("put", -0.5, 100.0, 100.0, 1.0, 0.02, 0.0)
        assert res.status == "below_intrinsic"


class TestIllConditioned:
    def test_deep_otm_short_expiry_reprices(self):
        # sigma = 20 pct, one week, 30 pct OTM: price ~ 1e-24. Any vol in
        # a wide range reprices to within absolute tolerance; the solver
        # must converge on price and report a tiny vega so downstream
        # analysis can flag the vol itself as unreliable.
        p = dict(option_type="call", s=100.0, k=130.0, t=7.0 / 365.0,
                 sigma=0.20, r=0.02, q=0.0)
        price = bsm_price(**p)
        assert price < 1e-15  # confirm the regime under test
        res = implied_vol("call", price, p["s"], p["k"], p["t"], p["r"], p["q"])
        assert res.converged
        assert abs(res.price_error) <= 1e-12 * p["s"]

    def test_near_intrinsic_deep_itm(self):
        # Deep ITM with low vol: optionality worth ~1e-8. Solver should
        # still converge and reprice exactly.
        p = dict(option_type="call", s=100.0, k=50.0, t=0.25,
                 sigma=0.05, r=0.02, q=0.0)
        price = bsm_price(**p)
        res = implied_vol("call", price, p["s"], p["k"], p["t"], p["r"], p["q"])
        assert res.converged
        assert abs(res.price_error) <= 1e-12 * p["s"]

    def test_diagnostics_populated(self):
        price = bsm_price("call", 100.0, 100.0, 1.0, 0.2, 0.02, 0.01)
        res = implied_vol("call", price, 100.0, 100.0, 1.0, 0.02, 0.01)
        assert res.iterations >= 1
        assert res.vega > 0.0
        assert abs(res.price_error) <= 1e-12 * 100.0
