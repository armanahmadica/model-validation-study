"""Stage 2: build the test grid and value every point with the
challenger library.

Outputs:
    results/challenger_valuations.csv  one row per grid point with the
        full input specification, challenger price, all analytic Greeks,
        and the model-free no-arbitrage bounds.
"""

from __future__ import annotations

import pathlib

import pandas as pd

from challenger import bsm_greeks, no_arbitrage_bounds
from challenger.grid import build_full_grid

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    rows = []
    for pt in build_full_grid():
        g = bsm_greeks(pt["option_type"], pt["s"], pt["k"], pt["t"],
                       pt["sigma"], pt["r"], pt["q"])
        lower, upper = no_arbitrage_bounds(pt["option_type"], pt["s"], pt["k"],
                                           pt["t"], pt["r"], pt["q"])
        rows.append({
            **pt,
            "price": g.price, "delta": g.delta, "gamma": g.gamma,
            "vega": g.vega, "theta": g.theta, "rho": g.rho,
            "lower_bound": lower, "upper_bound": upper,
        })
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "challenger_valuations.csv"
    df.to_csv(out, index=False, float_format="%.12g")

    n_core = (df["set"] == "core").sum()
    n_stress = (df["set"] == "stress").sum()
    print(f"grid points valued : {len(df)} ({n_core} core, {n_stress} stress)")
    print(f"written            : {out.relative_to(ROOT)}")
    print("\naxes coverage:")
    for col in ["moneyness", "tenor_label", "sigma", "r", "q"]:
        print(f"  {col:12s}: {sorted(df[col].unique().tolist())}")


if __name__ == "__main__":
    main()
