# FINCAD Pricing Instructions (Benchmark Leg)

You are producing the independent benchmark valuations for the Tier 1
validation study: 5,098 European options (5,040 core grid, 58 stress) to be
priced in FINCAD Analytics Suite via the Excel add-in on your Windows machine.

The pack contains no challenger values. Price it blind: do not copy anything
from this repository into the workbook except the inputs provided.

## Files

- `fincad_input.xlsx`: everything you need. Sheet `Inputs` has one row per
  option, sheet `Output_Template` is where results go, sheet `Config` records
  how you configured FINCAD.
- `fincad_input.csv` is the same input data in plain CSV if you prefer to
  build your own workbook.

## Step by step

1. Open `fincad_input.xlsx` on the machine with the FINCAD add-in loaded.
2. Identify the European option function in your FINCAD build. In most
   Analytics Suite versions this is `aaBSG` (generalized Black-Scholes with
   cost of carry) or an equivalent European equity option function that
   accepts a dividend yield. Use the FINCAD Function Wizard (Insert Function,
   FINCAD category) to see the exact signature and the list of statistics.
3. Check the function's documented conventions in the wizard, and record on
   the `Config` sheet:
   - which rate compounding it expects. The Inputs sheet provides BOTH
     `r_annual` and `r_continuous` (and `q_annual` / `q_continuous`).
     Feed the column matching the function's documentation, and write down
     which one you used. This is the single most likely source of a
     systematic mismatch, so please be precise here.
   - how time is specified (value date and expiry date, or a year fraction).
     If dates: use `value_date` and `expiry_date` exactly as given.
   - the units of theta (per day or per year), vega, and rho as documented.
4. In row 2 of a working area, reference the input cells and the function,
   requesting the fair value statistic. Fill down for all 5,098 rows. Repeat
   for delta, gamma, vega, theta, rho (one column per statistic). If a cost
   of carry input `b` is required rather than a dividend yield, derive it on
   the basis the function documents and record that on `Config`
   (`carry_input_used`). The carry in the generalized Black-Scholes is a
   continuously compounded log-drift, so it composes multiplicatively, not
   arithmetically:
   - continuous basis: `b_continuous = r_continuous - q_continuous`
   - annually compounded basis: `b_annual = (1 + r_annual) / (1 + q_annual) - 1`

   Subtracting the annual columns, `b = r_annual - q_annual`, is wrong by
   roughly q(r - q) — note that this is nonzero even at r = 0 — and on this
   grid it moves prices by up to hundreds of basis points of spot, far past
   the FAIL threshold. The comparison script probes for exactly this mistake
   (`b_annual_arithmetic_difference`), but it is much cheaper to avoid it.
5. Paste the resulting VALUES (paste special, values only, full precision:
   do not round or format-truncate) into the matching columns of
   `Output_Template`.
6. If any row returns an error code, leave its output cells blank and note
   the trade_id and the error text on the `Config` sheet notes row. Do not
   force a number. Errors are findings, not problems.
7. Save `Output_Template` as CSV named `fincad_output.csv` (File, Save As,
   CSV UTF-8) and send it back along with the completed Config answers.
   Place it in this `benchmark/` folder.

## What happens next

`scripts/compare_benchmark.py` joins your file on trade_id, applies the
pre-registered tolerances from `docs/tolerance_memo.md` (locked 2026-08-04,
before your results existed), classifies every metric at every point as
PASS, WARN, or FAIL, and runs automatic convention probes on any exceedance
to identify day count, compounding, or unit mismatches before attributing
anything to a genuine model difference.
