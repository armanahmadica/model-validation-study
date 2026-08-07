"""CRR binomial tree: convergence to the closed form and tree-internal
put-call parity."""

from __future__ import annotations

import math

import pytest

from challenger import bsm_price, crr_european

CASES = [
    dict(option_type="call", s=100.0, k=100.0, t=1.0, sigma=0.20, r=0.03, q=0.01),
    dict(option_type="put", s=100.0, k=110.0, t=0.5, sigma=0.40, r=0.02, q=0.03),
    dict(option_type="call", s=100.0, k=80.0, t=2.0, sigma=0.15, r=-0.01, q=0.02),
    dict(option_type="put", s=100.0, k=95.0, t=5.0, sigma=0.60, r=0.05, q=0.00),
]


@pytest.mark.parametrize("case", CASES)
def test_converges_to_closed_form(case):
    closed = bsm_price(**case)
    tree = crr_european(steps=1024, **case)
    assert tree == pytest.approx(closed, abs=0.01)


@pytest.mark.parametrize("case", CASES)
def test_error_shrinks_with_steps(case):
    closed = bsm_price(**case)
    err_coarse = abs(crr_european(steps=64, **case) - closed)
    err_fine = abs(crr_european(steps=1024, **case) - closed)
    assert err_fine < err_coarse


def test_tree_put_call_parity():
    # Parity holds inside a CRR tree exactly (linearity of discounted
    # expectation and exact forward reproduction), so the residual must
    # be at rounding level even for a coarse tree.
    s, k, t, sigma, r, q, steps = 100.0, 105.0, 1.0, 0.3, 0.02, 0.04, 128
    c = crr_european("call", s, k, t, sigma, r, q, steps)
    p = crr_european("put", s, k, t, sigma, r, q, steps)
    parity = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert (c - p) == pytest.approx(parity, abs=1e-9)


def test_probability_out_of_range_raises():
    with pytest.raises(ValueError, match="risk-neutral probability"):
        crr_european("call", 100.0, 100.0, 1.0, 0.01, 0.10, 0.0, steps=1)


def test_zero_vol_rejected():
    with pytest.raises(ValueError, match="sigma > 0"):
        crr_european("call", 100.0, 100.0, 1.0, 0.0, 0.02, 0.0, steps=64)
