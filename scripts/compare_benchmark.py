"""Stage 5: challenger versus FINCAD benchmark comparison.

Usage:
    python scripts/compare_benchmark.py                 compare against benchmark/fincad_output.csv
    python scripts/compare_benchmark.py --selftest     validate the pipeline on synthetic data

Applies the pre-registered tolerances (docs/tolerance_memo.md, locked
2026-08-04) to every metric at every grid point, then runs automatic
convention probes on exceedances so that day count, compounding, and unit
mismatches are identified before anything is attributed to a genuine model
difference.

Outputs:
    results/comparison_detail.csv    long format: one row per point per metric
    results/comparison_summary.csv   counts and percentiles per metric and zone
    figures/fig_price_error_heatmap.png
    figures/fig_price_error_hist.png
    results/selftest/...             when run with --selftest
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_style import CMAP_SEQ, INK_2, MUTED, SERIES, apply_style

from challenger import bsm_greeks, bsm_price, implied_vol
from challenger.conventions import annual_to_continuous, continuous_to_annual
from challenger.grid import CORE_TENORS, SPOT
from challenger.tolerances import (PRECISION_WATERMARK_GREEK,
                                   PRECISION_WATERMARK_PRICE, classify_error,
                                   is_liquid_zone)

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

GREEKS = ["delta", "gamma", "vega", "theta", "rho"]
METRICS = ["price"] + GREEKS + ["implied_vol"]

# Convention probes: name -> function(row) returning the challenger price
# under the alternate convention. If an alternate convention reproduces the
# benchmark within the PASS threshold, the point's exceedance is explained
# by that convention rather than by a model difference.
PRICE_PROBES = {
    "day_count_act360": lambda w: bsm_price(
        w.option_type, w.s, w.k, w.tenor_days / 360.0, w.sigma, w.r, w.q),
    "r_treated_as_annual": lambda w: bsm_price(
        w.option_type, w.s, w.k, w.t, w.sigma, annual_to_continuous(w.r), w.q),
    "r_annual_fed_as_continuous": lambda w: bsm_price(
        w.option_type, w.s, w.k, w.t, w.sigma, continuous_to_annual(w.r), w.q),
    "q_treated_as_annual": lambda w: bsm_price(
        w.option_type, w.s, w.k, w.t, w.sigma, w.r, annual_to_continuous(w.q)),
    "dividends_ignored": lambda w: bsm_price(
        w.option_type, w.s, w.k, w.t, w.sigma, w.r, 0.0),
}

# Greek unit probes: name -> (metric, transform of the CHALLENGER value).
GREEK_PROBES = {
    "theta_per_calendar_day": ("theta", lambda v: v / 365.0),
    "theta_sign_flipped": ("theta", lambda v: -v),
    "theta_per_day_sign_flipped": ("theta", lambda v: -v / 365.0),
    "vega_per_vol_point": ("vega", lambda v: v / 100.0),
    "rho_per_pct_point": ("rho", lambda v: v / 100.0),
}


def load_frames(output_path: pathlib.Path):
    ch = pd.read_csv(RESULTS / "challenger_valuations.csv")
    bm = pd.read_csv(output_path)
    missing_cols = {"trade_id", "fincad_price"} - set(bm.columns)
    if missing_cols:
        raise SystemExit(f"benchmark file lacks columns: {sorted(missing_cols)}")
    merged = ch.merge(bm, on="trade_id", how="left", validate="one_to_one")
    return merged


def evaluate(merged: pd.DataFrame) -> pd.DataFrame:
    detail = []
    for w in merged.itertuples():
        zone = "liquid" if is_liquid_zone(w.moneyness, w.t) else "wing"
        bench = {m: getattr(w, f"fincad_{m}", float("nan")) for m in ["price"] + GREEKS}
        if math.isnan(bench["price"]):
            detail.append({"trade_id": w.trade_id, "metric": "price", "zone": zone,
                           "challenger": w.price, "benchmark": float("nan"),
                           "err": float("nan"), "class": "MISSING", "explained_by": ""})
            continue

        for metric in ["price"] + GREEKS:
            chal = getattr(w, metric)
            bm_val = bench[metric]
            if math.isnan(bm_val):
                detail.append({"trade_id": w.trade_id, "metric": metric, "zone": zone,
                               "challenger": chal, "benchmark": bm_val,
                               "err": float("nan"), "class": "MISSING", "explained_by": ""})
                continue
            err, cls = classify_error(metric, chal, bm_val, w.s, w.moneyness, w.t)
            explained = ""
            if cls != "PASS":
                explained = probe_point(w, metric, bm_val)
            detail.append({"trade_id": w.trade_id, "metric": metric, "zone": zone,
                           "challenger": chal, "benchmark": bm_val,
                           "err": err, "class": cls, "explained_by": explained})

        # Implied vol of the benchmark price, versus the grid input vol.
        g = bsm_greeks(w.option_type, w.s, w.k, w.t, w.sigma, w.r, w.q)
        if g.vega >= 1e-2 * w.s:
            res = implied_vol(w.option_type, bench["price"], w.s, w.k, w.t, w.r, w.q)
            if res.converged:
                err, cls = classify_error("implied_vol", res.vol, w.sigma,
                                          w.s, w.moneyness, w.t)
                detail.append({"trade_id": w.trade_id, "metric": "implied_vol",
                               "zone": zone, "challenger": res.vol, "benchmark": w.sigma,
                               "err": err, "class": cls, "explained_by": ""})
            else:
                detail.append({"trade_id": w.trade_id, "metric": "implied_vol",
                               "zone": zone, "challenger": float("nan"),
                               "benchmark": w.sigma, "err": float("nan"),
                               "class": f"SOLVER:{res.status}", "explained_by": ""})
        else:
            # Identifiability rule from the tolerance memo, section 7.
            res = implied_vol(w.option_type, bench["price"], w.s, w.k, w.t, w.r, w.q)
            ok = res.converged and abs(res.price_error) <= 1e-7 * w.s
            detail.append({"trade_id": w.trade_id, "metric": "implied_vol",
                           "zone": zone, "challenger": res.vol if res.converged else float("nan"),
                           "benchmark": w.sigma, "err": float("nan"),
                           "class": "PASS_REPRICE" if ok else "FAIL_REPRICE",
                           "explained_by": "low_vega_reprice_rule"})
    return pd.DataFrame(detail)


def probe_point(w, metric: str, bm_val: float) -> str:
    hits = []
    if metric == "price":
        for name, fn in PRICE_PROBES.items():
            try:
                alt = fn(w)
            except ValueError:
                continue
            err, cls = classify_error("price", alt, bm_val, w.s, w.moneyness, w.t)
            if cls == "PASS":
                hits.append(name)
    else:
        for name, (m, transform) in GREEK_PROBES.items():
            if m != metric:
                continue
            alt = transform(getattr(w, metric))
            err, cls = classify_error(metric, alt, bm_val, w.s, w.moneyness, w.t)
            if cls == "PASS":
                hits.append(name)
    return "|".join(hits)


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (metric, zone), grp in detail.groupby(["metric", "zone"]):
        errs = grp["err"].dropna()
        counts = grp["class"].value_counts()
        rows.append({
            "metric": metric, "zone": zone, "points": len(grp),
            "pass": int(counts.get("PASS", 0) + counts.get("PASS_REPRICE", 0)),
            "warn": int(counts.get("WARN", 0)),
            "fail": int(sum(v for k, v in counts.items() if k.startswith("FAIL"))),
            "missing": int(counts.get("MISSING", 0)),
            "max_err": float(errs.max()) if len(errs) else float("nan"),
            "p95_err": float(np.percentile(errs, 95)) if len(errs) else float("nan"),
            "p99_err": float(np.percentile(errs, 99)) if len(errs) else float("nan"),
        })
    return pd.DataFrame(rows).sort_values(["metric", "zone"])


def precision_watermark(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, grp in detail.groupby("metric"):
        if metric == "implied_vol":
            continue
        errs = grp["err"].dropna()
        mark = PRECISION_WATERMARK_PRICE if metric == "price" else PRECISION_WATERMARK_GREEK
        rows.append({"metric": metric,
                     "above_precision_watermark": int((errs > mark).sum()),
                     "watermark": mark})
    return pd.DataFrame(rows)


def make_figures(detail: pd.DataFrame, merged: pd.DataFrame, outdir: pathlib.Path) -> None:
    apply_style()
    price = detail[(detail["metric"] == "price") & detail["err"].notna()].merge(
        merged[["trade_id", "moneyness", "tenor_label", "set"]], on="trade_id")

    core = price[price["set"] == "core"]
    pivot = core.pivot_table(index="moneyness", columns="tenor_label",
                             values="err", aggfunc="max") * 1e4  # bp of spot
    tenor_order = [lbl for _, lbl in CORE_TENORS]
    pivot = pivot[[c for c in tenor_order if c in pivot.columns]]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    vals = pivot.values.astype(float)
    logv = np.log10(np.clip(vals, 1e-12, None))
    im = ax.imshow(logv, cmap=CMAP_SEQ, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), [f"{m:.2f}" for m in pivot.index])
    ax.set_xlabel("tenor")
    ax.set_ylabel("moneyness K / S")
    ax.set_title("Challenger vs benchmark: log10 worst price error (bp of spot), core grid")
    ax.grid(False)
    mid = 0.5 * (np.nanmin(logv) + np.nanmax(logv))
    for i in range(logv.shape[0]):
        for j in range(logv.shape[1]):
            color = "#ffffff" if logv[i, j] > mid else INK_2
            ax.text(j, i, f"{logv[i, j]:.1f}", ha="center", va="center",
                    fontsize=8, color=color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("log10 price error in bp of spot", color=INK_2)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / "fig_price_error_heatmap.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    log_err = np.log10(np.clip(price["err"].values * 1e4, 1e-12, None))
    ax.hist(log_err, bins=48, color=SERIES[0], edgecolor="#fcfcfb", linewidth=0.4)
    for x, label in [(np.log10(0.1), "PASS limit 0.1 bp"), (np.log10(1.0), "WARN limit 1 bp")]:
        ax.axvline(x, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(x, ax.get_ylim()[1] * 0.95, f" {label}", color=INK_2, fontsize=8, va="top")
    ax.set_xlabel("log10 price error in bp of spot")
    ax.set_ylabel("grid points")
    ax.set_title("Distribution of challenger vs benchmark price errors")
    fig.tight_layout()
    fig.savefig(outdir / "fig_price_error_hist.png")
    plt.close(fig)


def run_comparison(output_path: pathlib.Path, results_dir: pathlib.Path,
                   figures_dir: pathlib.Path, label: str) -> pd.DataFrame:
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    merged = load_frames(output_path)
    detail = evaluate(merged)
    detail.to_csv(results_dir / "comparison_detail.csv", index=False, float_format="%.10g")
    summary = summarize(detail)
    summary.to_csv(results_dir / "comparison_summary.csv", index=False, float_format="%.6g")
    wm = precision_watermark(detail)
    wm.to_csv(results_dir / "precision_watermark.csv", index=False, float_format="%.3g")
    make_figures(detail, merged, figures_dir)

    print(f"\n[{label}] classification counts by metric:")
    tab = detail.groupby(["metric", "class"]).size().unstack(fill_value=0)
    print(tab.to_string())
    explained = detail[(detail["class"] != "PASS") & (detail["explained_by"] != "")]
    if len(explained):
        print(f"\n[{label}] convention probes explaining exceedances:")
        print(explained.groupby(["metric", "explained_by"]).size().to_string())
    return detail


def selftest() -> None:
    """Validate the pipeline itself on synthetic benchmark files."""
    ch = pd.read_csv(RESULTS / "challenger_valuations.csv")
    st_dir = RESULTS / "selftest"
    st_dir.mkdir(parents=True, exist_ok=True)

    # Case 1: benchmark identical to challenger. Everything must PASS.
    exact = pd.DataFrame({"trade_id": ch["trade_id"]})
    for m in ["price"] + GREEKS:
        exact[f"fincad_{m}"] = ch[m]
    exact_path = st_dir / "synthetic_exact.csv"
    exact.to_csv(exact_path, index=False, float_format="%.17g")
    detail = run_comparison(exact_path, st_dir / "exact", st_dir / "exact", "selftest exact")
    bad = detail[~detail["class"].isin(["PASS", "PASS_REPRICE"])]
    assert len(bad) == 0, f"exact selftest produced non-PASS rows:\n{bad.head()}"
    print("selftest 1 (exact copy): PASS, all rows classified PASS")

    # Case 2: inject known convention mismatches. The pipeline must flag
    # them and the probes must name the cause.
    inj = exact.copy()
    grid = ch.set_index("trade_id")
    prices_360 = []
    for tid in inj["trade_id"]:
        w = grid.loc[tid]
        prices_360.append(bsm_price(w["option_type"], w["s"], w["k"],
                                    w["tenor_days"] / 360.0, w["sigma"], w["r"], w["q"]))
    inj["fincad_price"] = prices_360              # day count ACT/360
    inj["fincad_theta"] = ch["theta"].values / 365.0   # theta per day
    inj["fincad_vega"] = ch["vega"].values / 100.0     # vega per vol point
    inj_path = st_dir / "synthetic_injected.csv"
    inj.to_csv(inj_path, index=False, float_format="%.17g")
    detail = run_comparison(inj_path, st_dir / "injected", st_dir / "injected",
                            "selftest injected")

    price_rows = detail[detail["metric"] == "price"]
    flagged = price_rows[price_rows["class"] != "PASS"]
    explained = flagged[flagged["explained_by"].str.contains("day_count_act360", na=False)]
    assert len(flagged) > 0, "injected day count mismatch was not flagged at all"
    frac = len(explained) / len(flagged)
    assert frac > 0.95, f"probe explained only {frac:.1%} of flagged price rows"

    theta_rows = detail[(detail["metric"] == "theta") & (detail["class"] != "PASS")]
    theta_named = theta_rows["explained_by"].str.contains("theta_per_calendar_day", na=False)
    vega_rows = detail[(detail["metric"] == "vega") & (detail["class"] != "PASS")]
    vega_named = vega_rows["explained_by"].str.contains("vega_per_vol_point", na=False)
    assert len(theta_rows) and theta_named.mean() > 0.95, "theta unit probe failed"
    assert len(vega_rows) and vega_named.mean() > 0.95, "vega unit probe failed"
    print(f"selftest 2 (injected mismatches): PASS")
    print(f"  price rows flagged {len(flagged)}, {frac:.1%} attributed to day_count_act360")
    print(f"  theta rows flagged {len(theta_rows)}, {theta_named.mean():.1%} attributed to per-day units")
    print(f"  vega rows flagged {len(vega_rows)}, {vega_named.mean():.1%} attributed to per-point units")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--benchmark-file", default=str(ROOT / "benchmark" / "fincad_output.csv"))
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    path = pathlib.Path(args.benchmark_file)
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Price benchmark/fincad_input.xlsx in FINCAD "
            f"(see benchmark/FINCAD_INSTRUCTIONS.md), export fincad_output.csv, "
            f"then re-run this script.")
    run_comparison(path, RESULTS, FIGURES, "benchmark")


if __name__ == "__main__":
    main()
