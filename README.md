# Independent Validation of Derivative Pricing Models

A portfolio project structured as a Model Risk Management validation exercise:
from-scratch challenger implementations of derivative pricing models are
validated against FINCAD Analytics Suite as the vendor benchmark, following
the expectations of OSFI Guideline E-23 and Federal Reserve SR 11-7.

Tier 1 (current): European equity options under Black-Scholes-Merton with a
continuous dividend yield. Price, five analytic Greeks, implied volatility.
Tier 2 (planned): American options (binomial, LSMC), Black-76 caps/floors and
swaptions. Tier 3 (planned): vanilla IRS off a bootstrapped SOFR/CORRA curve.

## Repository layout

```
src/challenger/     challenger pricing library, no pricing library imports
  bsm.py            closed-form BSM price and analytic Greeks
  implied_vol.py    safeguarded Newton implied vol solver with diagnostics
  binomial.py       CRR tree (European), used for convergence checks
  grid.py           the 5,040 point core grid and 58 point stress grid
  tolerances.py     pre-registered PASS/WARN/FAIL thresholds
  conventions.py    day count and compounding conversions
tests/              pytest suite, 2,225 tests, all seeded and reproducible
scripts/            study stages, run in order:
  generate_grid.py        value the grid with the challenger
  run_internal_checks.py  benchmark-independent consistency checks C1-C9
  make_fincad_pack.py     build the blind FINCAD pricing pack
  compare_benchmark.py    tolerance classification and convention probes
                          (--selftest validates the pipeline itself)
docs/tolerance_memo.md    acceptance criteria, locked before benchmark receipt
benchmark/                FINCAD input pack, instructions, and (when priced)
                          the returned fincad_output.csv
results/                  CSV outputs of every stage
figures/                  publication figures
```

## Reproducing

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # minimum versions
.venv/bin/pip install -e .
.venv/bin/python -m pytest                  # 2,225 tests
.venv/bin/python scripts/generate_grid.py
.venv/bin/python scripts/run_internal_checks.py
.venv/bin/python scripts/make_fincad_pack.py
.venv/bin/python scripts/compare_benchmark.py --selftest
```

All random draws are seeded; the value date is fixed at 2026-08-04; tenors
are whole calendar days so ACT/365F year fractions are exact on both engines.

## Status

- [x] Challenger library and unit tests (2,225 passing)
- [x] Internal consistency checks C1-C9 (16 checks, 0 failures)
- [x] Tolerance memo pre-registered (2026-08-04)
- [x] FINCAD pack generated, comparison pipeline self-tested
- [ ] Benchmark leg: price benchmark/fincad_input.xlsx in FINCAD Excel
      (see benchmark/FINCAD_INSTRUCTIONS.md), return fincad_output.csv
- [ ] Comparison run, root cause analysis, validation report, one-pager

## Findings so far (internal phase)

1. Maturity monotonicity is not a valid check for European calls under
   negative rates: the discounted strike grows with maturity and deep ITM
   calls legitimately lose value. The check was scoped to q = 0 and r >= 0;
   the initial unscoped version failing was a test-design error, not a
   model error.
2. Implied vol is fundamentally unidentifiable on near-intrinsic price
   plateaus: deep ITM points show prices flat at double precision across
   wide vol ranges. The solver contract is therefore price-based, with
   vega-banded acceptance criteria (see run_internal_checks.py, C7).
3. Plain central-difference gamma carries visible O(h^2) truncation error
   in low-vol wings; Richardson extrapolation confirms the analytic gamma
   to 5e-13. Probe design matters as much as model design.

## License

MIT — see [LICENSE](LICENSE).
