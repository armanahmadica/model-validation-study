# Tolerance Memo: Challenger versus FINCAD Benchmark Comparison

Author: Arman Ahmadi, Independent Validation (portfolio project)
Date locked: 2026-08-04
Status: PRE-REGISTERED. This memo was written and committed to the repository
before any FINCAD benchmark results were received or inspected. Under the
effective challenge principle of SR 11-7 and OSFI Guideline E-23, acceptance
criteria are fixed in advance so they cannot drift to accommodate observed
errors. Any later change to these thresholds requires a documented rationale
and would be disclosed in the validation report.

## 1. Scope

Applies to the Tier 1 comparison: European equity options under
Black-Scholes-Merton with continuous dividend yield, challenger implementation
(this repository) versus FINCAD Analytics Suite (Excel add-in), across the
5,040 point core grid and 58 point stress grid defined in
`src/challenger/grid.py`.

## 2. Error measures

All price-like measures are normalized by spot (S = 100), so thresholds read
directly in basis points of spot notional. Greeks are first converted to the
market-standard sensitivity units in which desks consume them, then normalized:

| Metric | Error measure |
|---|---|
| Price | abs(challenger - benchmark) / S |
| Delta | abs(challenger - benchmark), unitless |
| Gamma | abs(dollar gamma difference for a 1 percent spot move) / S, where dollar gamma = 0.5 x gamma x (0.01 S)^2 |
| Vega | abs(per-vol-point vega difference) / S (per-unit vega / 100) |
| Theta | abs(per-calendar-day theta difference) / S (per-year theta / 365) |
| Rho | abs(per-percentage-point rho difference) / S (per-unit rho / 100) |
| Implied vol | abs(challenger IV of the benchmark price - grid input vol), in vol units |

## 3. Zones

Liquid zone: 0.90 <= K/S <= 1.10 and T <= 2 years. These points correspond to
actively quoted listed options where pricing precision matters most and where
both engines are best conditioned.

Wing and stress zone: everything else. Greeks there are small, ill-conditioned,
or both, so Greek tolerances relax by a factor of 10. The price tolerance does
not relax: a dollar of mispricing is equally material wherever it occurs.

## 4. Thresholds (materiality layer)

Classification per metric per point: PASS if error <= pass threshold, WARN if
error <= warn threshold, FAIL otherwise. bp means basis points of spot.

| Metric | Liquid PASS | Liquid WARN | Wing PASS | Wing WARN |
|---|---|---|---|---|
| Price | 0.1 bp | 1.0 bp | 0.1 bp | 1.0 bp |
| Delta | 1e-4 | 1e-3 | 1e-3 | 1e-2 |
| Gamma (dollar, 1 pct move) | 0.1 bp | 1.0 bp | 1.0 bp | 10 bp |
| Vega (per vol point) | 0.1 bp | 1.0 bp | 1.0 bp | 10 bp |
| Theta (per day) | 0.1 bp | 1.0 bp | 1.0 bp | 10 bp |
| Rho (per pct point) | 0.1 bp | 1.0 bp | 1.0 bp | 10 bp |
| Implied vol | 1e-6 | 1e-4 | 1e-5 | 1e-3 |

## 5. Justification

Price. Listed equity option bid-ask spreads are rarely tighter than several
basis points of spot even at the money. A challenger-benchmark gap of 0.1 bp
of notional is at least an order of magnitude inside any actionable valuation
difference, so it cannot change a P&L, a margin call, or a limit breach: PASS.
Between 0.1 and 1 bp the difference is still economically negligible for
valuation but is far above double-precision agreement for identical closed
forms, so it signals a convention or implementation difference worth
explaining: WARN. Above 1 bp of notional the difference could survive netting
across a book and is treated as a genuine model difference: FAIL.

Delta. A delta gap of 1e-4 on a position hedged in 100-share lots misplaces
the hedge by one lot only at a 1 million share equivalent position, which is
below rebalancing noise: PASS. 1e-3 begins to interact with realistic hedge
tolerances: WARN boundary.

Gamma, vega, theta, rho. Converted to the P&L impact of standard market moves
(1 percent spot, 1 vol point, 1 calendar day, 1 percentage point of rate), a
0.1 bp of notional impact is inside quoting noise; the same 10x logic as price
sets the WARN and FAIL boundaries.

Implied vol. Vol surfaces are quoted to roughly 1 bp of vol (1e-4) at their
finest. Agreement to 1e-6 means the engines are numerically interchangeable
for surface construction: PASS. Between 1e-6 and 1e-4 the difference is
invisible in quoting but numerically real: WARN.

Zone relaxation. In the wings, Greeks approach zero and lose economic meaning;
conditioning analysis in the internal study (results/iv_roundtrip.csv) shows
vega falling below identifiability thresholds there. Relaxing Greek tolerances
10x prevents the study from manufacturing findings out of noise on quantities
nobody hedges with. Price does not relax, as argued above.

## 6. Precision layer (reported, does not drive ratings)

Both engines implement the same closed form in IEEE double precision. When
conventions are mapped correctly, agreement should be near machine level:

- Price: abs error / spot <= 1e-9
- Greeks (in the per-unit measures of section 2): abs error <= 1e-8

Points that PASS on materiality but exceed these watermarks are counted,
plotted, and root-caused in the report. Systematic exceedances typically
reveal day count, compounding, or calendar convention mismatches long before
they become material, which is exactly the early warning a validation
function wants.

## 7. Implied vol identifiability

Where the challenger vega at the solution is below 0.01 x S, the option price
carries too little vol information for any solver to recover it (the internal
study demonstrates price plateaus flat at double precision across wide vol
ranges on deep ITM points). At those points the implied vol metric is replaced
by a reprice criterion: the challenger IV of the benchmark price must reprice
the benchmark price to within 0.001 bp of spot. This rule was fixed from the
internal study, before benchmark receipt.

## 8. Aggregation and findings

- Every FAIL point is investigated individually and appears in the report
  with a root cause. Any unexplained FAIL is a High severity finding.
- A WARN rate above 5 percent of points in any metric-zone cell, or any
  systematic WARN pattern attributable to a single cause, is a Medium
  severity finding with a recommended remediation.
- Isolated WARN points below that rate are documented as Low severity
  observations.
- Precision-layer exceedances never rate above Medium on their own and are
  reported with their diagnosed cause.

## 9. Known convention risks logged in advance

These are the mismatches the comparison script probes for automatically when
a point exceeds thresholds:

1. Rate compounding: FINCAD functions typically take annually compounded
   rates; the challenger uses continuous. The input pack carries both, and
   feeding the wrong column is the single most likely source of systematic
   error.
2. Theta units and sign: per day versus per year, and sign convention.
3. Vega and rho scaling: per vol point / per percentage point versus per unit.
4. Day count: ACT/365F (challenger) versus ACT/360 or a calendar-adjusted
   basis.
5. Dividend treatment: continuous yield versus none.
