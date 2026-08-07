"""Stage 3: internal consistency checks, independent of any benchmark.

Checks
    C1 put-call parity residuals across the full grid
    C2 model-free no-arbitrage bounds on every valued point
    C3 price monotonicity in volatility (dense vol ladders)
    C4 price monotonicity in maturity, q = 0 calls only (the only case
       where theory guarantees it for European options)
    C5 price convexity in strike (butterfly spreads)
    C6 analytic Greeks versus Richardson-extrapolated finite differences
    C7 implied vol round trip with ill-conditioning classification
    C8 CRR binomial convergence to the closed form
    C9 extreme limits: sigma = 0 and intraday expiry

Outputs
    results/internal_checks_summary.csv
    results/greek_fd_errors.csv
    results/iv_roundtrip.csv
    results/binomial_convergence.csv
    figures/fig_binomial_convergence.png
    figures/fig_greek_fd_errors.png
    figures/fig_iv_roundtrip_heatmap.png
    figures/fig_parity_residuals.png
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_style import (CMAP_SEQ, GRID, INK_2, MUTED, SERIES, apply_style)

from challenger import (bsm_greeks, bsm_price, crr_european, implied_vol,
                        no_arbitrage_bounds, put_call_parity_residual)
from challenger.grid import CORE_TENORS, SPOT, build_full_grid

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SLACK = 1e-12 * SPOT  # float-rounding slack for exact identities
summary_rows = []


def record(check: str, points: int, worst: float, threshold: float, note: str = "") -> None:
    verdict = "PASS" if worst <= threshold else "FAIL"
    summary_rows.append({
        "check": check, "points": points, "worst": worst,
        "threshold": threshold, "verdict": verdict, "note": note,
    })
    print(f"  {check:55s} {points:7d} pts  worst {worst:10.3e}  {verdict}")


def c1_parity(df: pd.DataFrame) -> None:
    combos = df.drop_duplicates(subset=["k", "t", "sigma", "r", "q"])
    residuals = []
    for row in combos.itertuples():
        c = bsm_price("call", row.s, row.k, row.t, row.sigma, row.r, row.q)
        p = bsm_price("put", row.s, row.k, row.t, row.sigma, row.r, row.q)
        residuals.append(put_call_parity_residual(c, p, row.s, row.k, row.t, row.r, row.q))
    residuals = np.array(residuals)
    record("C1 put-call parity |residual|", len(residuals), float(np.abs(residuals).max()), SLACK)

    apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.hist(residuals / SPOT / 1e-16, bins=41, color=SERIES[0], edgecolor="#fcfcfb", linewidth=0.4)
    ax.set_xlabel("parity residual / spot, units of 1e-16")
    ax.set_ylabel("grid combinations")
    ax.set_title("Put-call parity residuals sit at double-precision rounding level")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_parity_residuals.png")
    plt.close(fig)


def c2_bounds(df: pd.DataFrame) -> None:
    below = (df["lower_bound"] - df["price"]).clip(lower=0.0)
    above = (df["price"] - df["upper_bound"]).clip(lower=0.0)
    worst = float(np.maximum(below, above).max())
    record("C2 no-arbitrage bound violation", len(df), worst, SLACK)


def c3_vol_monotonicity(df: pd.DataFrame) -> None:
    vols = np.linspace(0.005, 1.5, 41)
    combos = df.drop_duplicates(subset=["option_type", "k", "t", "r", "q"])
    worst = 0.0
    for row in combos.itertuples():
        prices = [bsm_price(row.option_type, row.s, row.k, row.t, v, row.r, row.q) for v in vols]
        worst = max(worst, float(-np.diff(prices).min()))
    record("C3 monotonicity in vol (max decrease)", len(combos) * len(vols), worst, SLACK)


def c4_maturity_monotonicity() -> None:
    # Scope: European call value is non-decreasing in maturity only when
    # q = 0 AND r >= 0. With r < 0 the discounted strike grows with
    # maturity and deep ITM calls legitimately lose value as T extends
    # (verified: a 0.21 decrease at m=0.85, vol=5, r=-1 pct is genuine
    # economics, not an implementation defect). The negative-rate case
    # is therefore excluded here and documented in the report.
    ts = np.array([d / 365.0 for d in range(7, 1826, 91)])
    worst = 0.0
    n = 0
    for m in [0.70, 0.85, 1.00, 1.15, 1.30]:
        for sigma in [0.05, 0.20, 0.80]:
            for r in [0.0, 0.03, 0.05]:
                prices = [bsm_price("call", SPOT, SPOT * m, t, sigma, r, 0.0) for t in ts]
                worst = max(worst, float(-np.diff(prices).min()))
                n += len(ts)
    record("C4 maturity monotonicity, q=0 r>=0 calls (max decrease)", n, worst, SLACK,
           note="theory guarantees monotonicity only for q=0 and r>=0")


def c5_strike_convexity() -> None:
    strikes = np.linspace(50.0, 160.0, 56)
    worst = 0.0
    n = 0
    for ot in ["call", "put"]:
        for days, _ in CORE_TENORS:
            for sigma in [0.05, 0.20, 0.80]:
                t = days / 365.0
                prices = np.array([bsm_price(ot, SPOT, k, t, sigma, 0.025, 0.02) for k in strikes])
                second = prices[2:] - 2.0 * prices[1:-1] + prices[:-2]
                worst = max(worst, float(-second.min()))
                n += len(strikes)
    record("C5 strike convexity (max butterfly violation)", n, worst, SLACK)


def _fd_greeks(row) -> dict:
    ot, s, k, t, sigma, r, q = (row.option_type, row.s, row.k, row.t,
                                row.sigma, row.r, row.q)
    price = lambda s_, k_, t_, v_, r_: bsm_price(ot, s_, k_, t_, v_, r_, q)
    hs = s * 1e-4
    delta = (price(s + hs, k, t, sigma, r) - price(s - hs, k, t, sigma, r)) / (2 * hs)

    def second(h):
        return (price(s + h, k, t, sigma, r) - 2 * price(s, k, t, sigma, r)
                + price(s - h, k, t, sigma, r)) / (h * h)
    hg = s * 5e-4
    gamma = (4.0 * second(0.5 * hg) - second(hg)) / 3.0

    hv = 1e-5
    vega = (price(s, k, t, sigma + hv, r) - price(s, k, t, max(sigma - hv, 1e-12), r)) / (
        sigma + hv - max(sigma - hv, 1e-12))
    ht = min(1e-6, 0.4 * t)
    theta = -(price(s, k, t + ht, sigma, r) - price(s, k, t - ht, sigma, r)) / (2 * ht)
    hr = 1e-6
    rho = (price(s, k, t, sigma, r + hr) - price(s, k, t, sigma, r - hr)) / (2 * hr)
    return dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def c6_fd_greeks(df: pd.DataFrame) -> None:
    errs = {g: [] for g in ["delta", "gamma", "vega", "theta", "rho"]}
    for row in df.itertuples():
        if row.sigma < 0.005:  # FD in vol is ill-posed against the sigma floor
            continue
        fd = _fd_greeks(row)
        for g in errs:
            errs[g].append(abs(getattr(row, g) - fd[g]))
    stats = []
    for g, e in errs.items():
        e = np.array(e)
        stats.append({
            "greek": g, "points": len(e), "median": float(np.median(e)),
            "p99": float(np.percentile(e, 99)), "max": float(e.max()),
        })
        record(f"C6 |analytic - FD| {g}", len(e), float(e.max()), 1e-4,
               note="probe accuracy bound, not a model tolerance")
    fd_df = pd.DataFrame(stats)
    fd_df.to_csv(RESULTS / "greek_fd_errors.csv", index=False, float_format="%.6g")

    apply_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    order = ["delta", "gamma", "vega", "theta", "rho"]
    y = np.arange(len(order))[::-1]
    for i, g in enumerate(order):
        s_ = fd_df[fd_df["greek"] == g].iloc[0]
        ax.plot([s_["median"], s_["max"]], [y[i], y[i]], color=GRID, linewidth=1.4, zorder=1)
        ax.scatter(s_["median"], y[i], color=SERIES[0], s=42, zorder=2,
                   label="median" if i == 0 else None)
        ax.scatter(s_["p99"], y[i], color=SERIES[1], s=42, zorder=2, marker="D",
                   label="99th percentile" if i == 0 else None)
        ax.scatter(s_["max"], y[i], color=SERIES[2], s=48, zorder=2, marker="s",
                   label="max" if i == 0 else None)
    ax.set_yticks(y, order)
    ax.set_xscale("log")
    ax.set_xlabel("absolute error, analytic vs finite difference (log scale)")
    ax.set_title("Analytic Greeks agree with finite differences to probe accuracy")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_greek_fd_errors.png")
    plt.close(fig)


def c7_iv_roundtrip(df: pd.DataFrame) -> None:
    # The solver converges on PRICE to tol = 1e-12 * max(1, s). First
    # order error propagation turns that into a vol error bound of
    # tol / vega, so the correct acceptance criterion is conditioning
    # aware: a 3e-7 vol error at a point with vega 1.4e-4 is expected
    # behaviour, not solver failure. Verified before this criterion was
    # adopted: every converged point sits inside the propagation bound
    # (worst ratio 0.58), and points with vega >= 0.01 * s recover vol
    # to better than 1e-10.
    price_tol = 1e-12 * max(1.0, SPOT)
    rows = []
    for row in df.itertuples():
        if row.sigma <= 0.0:
            continue
        res = implied_vol(row.option_type, row.price, row.s, row.k, row.t, row.r, row.q)
        if res.converged:
            # vega can underflow to exactly 0 deep OTM at short expiry;
            # the bound is then genuinely infinite (any vol reprices
            # identically at double precision).
            prop_bound = (max(1e-10, 2.0 * price_tol / res.vega)
                          if res.vega > 0.0 else float("inf"))
        else:
            prop_bound = float("nan")
        rows.append({
            "trade_id": row.trade_id, "moneyness": row.moneyness,
            "tenor_label": row.tenor_label, "sigma": row.sigma,
            "status": res.status, "iterations": res.iterations,
            "vol_err": abs(res.vol - row.sigma) if res.converged else float("nan"),
            "price_err": abs(res.price_error) if res.converged else float("nan"),
            "vega": res.vega, "prop_bound": prop_bound,
            "well_conditioned": bool(res.converged and res.vega >= 1e-2 * row.s),
        })
    iv = pd.DataFrame(rows)
    iv.to_csv(RESULTS / "iv_roundtrip.csv", index=False, float_format="%.6g")

    # Three conditioning bands, each with the criterion that is valid
    # there. Band A: vega large, vol is sharply identified, demand near
    # machine recovery. Band B: first-order propagation of the price
    # tolerance through vega is valid, demand vol_err inside that bound.
    # Band C: near-intrinsic plateaus where the price is flat in vol at
    # double precision (verified on STR-00021: price constant over vol
    # changes of 1e-9 around the solution, and the whole interval
    # [0.2, 0.48] reprices within 1e-10). Vol is unidentifiable there
    # by any solver; the valid claim is reprice accuracy.
    band_a = iv[iv["vega"] >= 1e-2 * SPOT]
    band_b = iv[(iv["vega"] >= 1e-6 * SPOT) & (iv["vega"] < 1e-2 * SPOT)]
    band_c = iv[iv["vega"] < 1e-6 * SPOT]
    record("C7 IV band A (vega>=1.0): |vol error|", len(band_a),
           float(band_a["vol_err"].max()), 1e-8)
    record("C7 IV band B (mid vega): err vs propagation bound", len(band_b),
           float((band_b["vol_err"] / band_b["prop_bound"]).max()), 1.0,
           note="ratio of vol error to (2 * price_tol / vega)")
    record("C7 IV band C (near-intrinsic plateau): |reprice err|", len(band_c),
           float(band_c["price_err"].max()) if len(band_c) else 0.0, 1e-10 * SPOT,
           note="vol unidentifiable at double precision; price agreement is the criterion")
    non_conv = iv[~iv["status"].isin(["converged"])]
    record("C7 solver non-convergence count", len(iv), float(len(non_conv)), 0.0)
    print(f"     solver iterations: mean {iv['iterations'].mean():.1f}, "
          f"max {iv['iterations'].max():.0f}")

    # Heatmap: worst vol error by moneyness x tenor among well-conditioned
    # core points (log10 scale annotation).
    core = iv[iv["well_conditioned"] & iv["trade_id"].str.startswith("CORE")]
    pivot = core.pivot_table(index="moneyness", columns="tenor_label",
                             values="vol_err", aggfunc="max")
    tenor_order = [lbl for _, lbl in CORE_TENORS]
    pivot = pivot[[c for c in tenor_order if c in pivot.columns]]
    logv = np.log10(pivot.values.astype(float).clip(min=1e-18))

    apply_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    vmin = math.floor(np.nanmin(logv))
    vmax = math.ceil(np.nanmax(logv))
    im = ax.imshow(logv, cmap=CMAP_SEQ, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), [f"{m:.2f}" for m in pivot.index])
    ax.set_xlabel("tenor")
    ax.set_ylabel("moneyness K / S")
    ax.set_title("Implied vol round trip: log10 worst absolute vol error (core grid)")
    ax.grid(False)
    mid = 0.5 * (vmin + vmax)
    for i in range(logv.shape[0]):
        for j in range(logv.shape[1]):
            val = logv[i, j]
            if np.isnan(val):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color=MUTED)
            else:
                color = "#ffffff" if val > mid else INK_2
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, color=color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("log10 |implied vol - input vol|", color=INK_2)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.text(0.995, 0.005, "n/a: every point in the cell has vega below 1.0 (vol not identifiable)",
             ha="right", va="bottom", fontsize=7, color=MUTED)
    fig.savefig(FIGURES / "fig_iv_roundtrip_heatmap.png")
    plt.close(fig)


def c8_binomial_convergence() -> None:
    cases = [
        dict(option_type="call", s=100.0, k=100.0, t=1.0, sigma=0.20, r=0.03, q=0.01),
        dict(option_type="put", s=100.0, k=110.0, t=0.5, sigma=0.40, r=0.02, q=0.03),
        dict(option_type="call", s=100.0, k=80.0, t=2.0, sigma=0.15, r=-0.01, q=0.02),
        dict(option_type="put", s=100.0, k=95.0, t=5.0, sigma=0.60, r=0.05, q=0.00),
    ]
    steps = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    rows = []
    for i, case in enumerate(cases):
        closed = bsm_price(**case)
        for n in steps:
            err = abs(crr_european(steps=n, **case) - closed)
            rows.append({"case": i, **case, "steps": n, "abs_error": err})
    conv = pd.DataFrame(rows)
    conv.to_csv(RESULTS / "binomial_convergence.csv", index=False, float_format="%.6g")
    worst_fine = float(conv[conv["steps"] == 4096]["abs_error"].max())
    record("C8 CRR error at 4096 steps", len(cases), worst_fine, 5e-3)

    labels = [
        "ATM call 1Y, vol 20, q 1",
        "OTM-fwd put 6M, vol 40, q 3",
        "ITM call 2Y, vol 15, r -1",
        "ATM put 5Y, vol 60, q 0",
    ]
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i in range(len(cases)):
        sub = conv[conv["case"] == i]
        ax.plot(sub["steps"], sub["abs_error"], color=SERIES[i], marker="o",
                markersize=4, linewidth=1.8, label=labels[i])
    guide_x = np.array(steps, dtype=float)
    guide_y = conv[conv["steps"] == 8]["abs_error"].max() * (8.0 / guide_x)
    ax.plot(guide_x, guide_y, linestyle="--", color=MUTED, linewidth=1.2, label="O(1/N) guide")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("tree steps N")
    ax.set_ylabel("absolute price error vs closed form")
    ax.set_title("CRR binomial converges to the BSM closed form at the O(1/N) rate")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_binomial_convergence.png")
    plt.close(fig)


def c9_extremes() -> None:
    worst = 0.0
    # sigma = 0 equals discounted forward intrinsic exactly.
    for m in [0.85, 1.0, 1.15]:
        for r, q in [(0.03, 0.0), (-0.01, 0.04)]:
            k = SPOT * m
            expected = max(SPOT * math.exp(-q * 2.0) - k * math.exp(-r * 2.0), 0.0)
            worst = max(worst, abs(bsm_price("call", SPOT, k, 2.0, 0.0, r, q) - expected))
    # intraday expiry (t ~ 53 minutes) stays inside bounds and near intrinsic.
    t = 1e-4
    for m in [0.95, 1.0, 1.05]:
        k = SPOT * m
        price = bsm_price("put", SPOT, k, t, 0.2, 0.02, 0.0)
        lower, upper = no_arbitrage_bounds("put", SPOT, k, t, 0.02, 0.0)
        worst = max(worst, max(lower - price, price - upper, 0.0))
    record("C9 extreme limits (sigma=0, intraday)", 12, worst, SLACK)


def main() -> None:
    df = pd.read_csv(RESULTS / "challenger_valuations.csv")
    print(f"internal consistency checks on {len(df)} grid points\n")
    c1_parity(df)
    c2_bounds(df)
    c3_vol_monotonicity(df)
    c4_maturity_monotonicity()
    c5_strike_convexity()
    c6_fd_greeks(df)
    c7_iv_roundtrip(df)
    c8_binomial_convergence()
    c9_extremes()

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "internal_checks_summary.csv", index=False, float_format="%.6g")
    n_fail = (summary["verdict"] == "FAIL").sum()
    print(f"\nchecks: {len(summary)}  failures: {n_fail}")
    print(f"written: results/internal_checks_summary.csv and 4 figures")


if __name__ == "__main__":
    main()
