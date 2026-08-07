"""Challenger pricing library for the independent model validation study.

Tier 1: European equity options under Black-Scholes-Merton with a
continuous dividend yield. Closed-form price, analytic Greeks, implied
volatility solver, and a CRR binomial tree used for convergence checks.
"""

from .bsm import (
    BsmResult,
    OptionType,
    bsm_greeks,
    bsm_price,
    d1_d2,
    no_arbitrage_bounds,
    norm_cdf,
    norm_pdf,
    put_call_parity_residual,
)
from .binomial import crr_european
from .implied_vol import ImpliedVolResult, implied_vol

__version__ = "0.1.0"

__all__ = [
    "BsmResult",
    "OptionType",
    "bsm_greeks",
    "bsm_price",
    "d1_d2",
    "no_arbitrage_bounds",
    "norm_cdf",
    "norm_pdf",
    "put_call_parity_residual",
    "crr_european",
    "ImpliedVolResult",
    "implied_vol",
    "__version__",
]
