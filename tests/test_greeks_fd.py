"""Analytic Greeks versus central finite differences of the price.

Bump sizes balance truncation error O(h^2) against double-precision
roundoff O(eps / h); tolerances are set an order of magnitude above the
expected combined error, not loosened to make tests pass. The extreme
wings are exercised by dedicated limit tests, not by finite differences
(FD is itself ill-conditioned there, which would test the probe rather
than the model)."""

from __future__ import annotations

import pytest

from challenger import bsm_greeks, bsm_price
from conftest import draw_params

PARAMS = draw_params(seed=42, n=300, moderate=True)


def fd_delta(p, h_rel=1e-4):
    h = p["s"] * h_rel
    up = bsm_price(p["option_type"], p["s"] + h, p["k"], p["t"], p["sigma"], p["r"], p["q"])
    dn = bsm_price(p["option_type"], p["s"] - h, p["k"], p["t"], p["sigma"], p["r"], p["q"])
    return (up - dn) / (2.0 * h)


def fd_gamma(p, h_rel=5e-4):
    # Richardson-extrapolated central second difference. The plain
    # second difference carries O(h^2) truncation error that reaches
    # ~6e-8 in the low-vol wings (verified: error falls exactly 4x per
    # halving of h); extrapolation cancels the h^2 term and agrees with
    # the analytic gamma to ~5e-13 there.
    def second_diff(h):
        up = bsm_price(p["option_type"], p["s"] + h, p["k"], p["t"], p["sigma"], p["r"], p["q"])
        mid = bsm_price(p["option_type"], p["s"], p["k"], p["t"], p["sigma"], p["r"], p["q"])
        dn = bsm_price(p["option_type"], p["s"] - h, p["k"], p["t"], p["sigma"], p["r"], p["q"])
        return (up - 2.0 * mid + dn) / (h * h)

    h = p["s"] * h_rel
    return (4.0 * second_diff(0.5 * h) - second_diff(h)) / 3.0


def fd_vega(p, h=1e-5):
    up = bsm_price(p["option_type"], p["s"], p["k"], p["t"], p["sigma"] + h, p["r"], p["q"])
    dn = bsm_price(p["option_type"], p["s"], p["k"], p["t"], p["sigma"] - h, p["r"], p["q"])
    return (up - dn) / (2.0 * h)


def fd_theta(p, h=1e-6):
    # theta = -dV/dT (calendar time convention).
    up = bsm_price(p["option_type"], p["s"], p["k"], p["t"] + h, p["sigma"], p["r"], p["q"])
    dn = bsm_price(p["option_type"], p["s"], p["k"], p["t"] - h, p["sigma"], p["r"], p["q"])
    return -(up - dn) / (2.0 * h)


def fd_rho(p, h=1e-6):
    up = bsm_price(p["option_type"], p["s"], p["k"], p["t"], p["sigma"], p["r"] + h, p["q"])
    dn = bsm_price(p["option_type"], p["s"], p["k"], p["t"], p["sigma"], p["r"] - h, p["q"])
    return (up - dn) / (2.0 * h)


def assert_close(analytic, fd, rtol, atol, label, p):
    err = abs(analytic - fd)
    tol = atol + rtol * abs(analytic)
    assert err <= tol, (
        f"{label}: analytic {analytic:.10g} vs FD {fd:.10g}, "
        f"err {err:.3g} > tol {tol:.3g} at {p}"
    )


@pytest.mark.parametrize("p", PARAMS)
def test_delta(p):
    g = bsm_greeks(**p)
    assert_close(g.delta, fd_delta(p), rtol=1e-6, atol=1e-7, label="delta", p=p)


@pytest.mark.parametrize("p", PARAMS)
def test_gamma(p):
    g = bsm_greeks(**p)
    assert_close(g.gamma, fd_gamma(p), rtol=1e-5, atol=1e-8, label="gamma", p=p)


@pytest.mark.parametrize("p", PARAMS)
def test_vega(p):
    g = bsm_greeks(**p)
    assert_close(g.vega, fd_vega(p), rtol=1e-6, atol=1e-6, label="vega", p=p)


@pytest.mark.parametrize("p", PARAMS)
def test_theta(p):
    g = bsm_greeks(**p)
    assert_close(g.theta, fd_theta(p), rtol=1e-5, atol=1e-6, label="theta", p=p)


@pytest.mark.parametrize("p", PARAMS)
def test_rho(p):
    g = bsm_greeks(**p)
    assert_close(g.rho, fd_rho(p), rtol=1e-6, atol=1e-6, label="rho", p=p)
