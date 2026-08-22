"""Stage 4: build the FINCAD Excel pricing pack.

Outputs (all under benchmark/):
    fincad_input.csv             full input specification, one row per point
    fincad_input.xlsx            same inputs plus Output_Template and Config
                                 sheets ready to fill in Excel
    fincad_output_template.csv   the CSV layout expected back

Deliberately excluded: challenger prices and Greeks. The vendor leg of the
study is priced blind to preserve independence.

Rates are provided in BOTH continuous and annual compounding. FINCAD
European option functions (aaBSG and relatives) typically expect annually
compounded rates; feed whichever convention the chosen function documents,
and record the choice on the Config sheet.
"""

from __future__ import annotations

import datetime as dt
import pathlib

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from challenger.conventions import (continuous_to_annual, expiry_from_tenor_days,
                                    year_fraction_act365)
from challenger.grid import VALUE_DATE, build_full_grid

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark"

OUTPUT_COLS = ["trade_id", "fincad_price", "fincad_delta", "fincad_gamma",
               "fincad_vega", "fincad_theta", "fincad_rho"]

# openpyxl stamps the current wall clock into docProps/core.xml on save, so a
# regenerated pack differs from the committed one even when the inputs are
# identical. The value date is the only meaningful date in the pack: pin both
# document timestamps to it, so that a diff on benchmark/fincad_input.xlsx
# means the inputs really changed.
WORKBOOK_TIMESTAMP = dt.datetime.combine(VALUE_DATE, dt.time())

CONFIG_FIELDS = [
    ("fincad_version", "FINCAD product and version, e.g. Analytics Suite 2024"),
    ("function_name", "Exact worksheet function used, e.g. aaBSG"),
    ("stat_codes", "Statistic codes used for price and each Greek, from the function wizard"),
    ("rate_column_used", "r_annual or r_continuous"),
    ("yield_column_used", "q_annual or q_continuous"),
    ("carry_input_used", "if the function takes a cost of carry b: how it was "
                         "derived and on which basis (continuous b = r - q, or "
                         "annual b = (1+r)/(1+q) - 1); leave blank if the "
                         "function takes a dividend yield directly"),
    ("time_input", "dates (value and expiry) or year fraction; note the day count if shown"),
    ("theta_units", "per calendar day or per year; note sign convention"),
    ("vega_units", "per vol point (1 pct) or per unit vol"),
    ("rho_units", "per pct point or per unit rate"),
    ("notes", "anything unusual: warnings, overrides, points that errored"),
]


def build_input_frame() -> pd.DataFrame:
    rows = []
    for pt in build_full_grid():
        expiry = expiry_from_tenor_days(VALUE_DATE, pt["tenor_days"])
        assert abs(year_fraction_act365(VALUE_DATE, expiry) - pt["t"]) < 1e-15
        rows.append({
            "trade_id": pt["trade_id"],
            "set": pt["set"],
            "option_type": pt["option_type"],
            "spot": pt["s"],
            "strike": pt["k"],
            "value_date": VALUE_DATE.isoformat(),
            "expiry_date": expiry.isoformat(),
            "tenor_days": pt["tenor_days"],
            "t_act365": pt["t"],
            "volatility": pt["sigma"],
            "r_continuous": pt["r"],
            "r_annual": continuous_to_annual(pt["r"]),
            "q_continuous": pt["q"],
            "q_annual": continuous_to_annual(pt["q"]),
        })
    return pd.DataFrame(rows)


def write_xlsx(df: pd.DataFrame, path: pathlib.Path = BENCH / "fincad_input.xlsx") -> None:
    wb = Workbook()
    head_font = Font(bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="1F4E79")

    def style_header(ws, ncols: int) -> None:
        for c in range(1, ncols + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = head_font
            cell.fill = head_fill
            cell.alignment = Alignment(horizontal="center")
        ws.freeze_panes = "A2"

    ws = wb.active
    ws.title = "Inputs"
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    style_header(ws, len(df.columns))
    for i, col in enumerate(df.columns, start=1):
        ws.column_dimensions[get_column_letter(i)].width = max(12, len(col) + 2)

    ws_out = wb.create_sheet("Output_Template")
    ws_out.append(OUTPUT_COLS)
    for tid in df["trade_id"]:
        ws_out.append([tid] + [None] * (len(OUTPUT_COLS) - 1))
    style_header(ws_out, len(OUTPUT_COLS))
    for i, col in enumerate(OUTPUT_COLS, start=1):
        ws_out.column_dimensions[get_column_letter(i)].width = max(14, len(col) + 2)

    ws_cfg = wb.create_sheet("Config")
    ws_cfg.append(["field", "value (fill in)", "guidance"])
    for field, guidance in CONFIG_FIELDS:
        ws_cfg.append([field, None, guidance])
    style_header(ws_cfg, 3)
    ws_cfg.column_dimensions["A"].width = 22
    ws_cfg.column_dimensions["B"].width = 34
    ws_cfg.column_dimensions["C"].width = 78

    wb.properties.created = WORKBOOK_TIMESTAMP
    wb.properties.modified = WORKBOOK_TIMESTAMP
    wb.save(path)


def main() -> None:
    df = build_input_frame()
    df.to_csv(BENCH / "fincad_input.csv", index=False, float_format="%.12g")
    pd.DataFrame(columns=OUTPUT_COLS).to_csv(
        BENCH / "fincad_output_template.csv", index=False)
    write_xlsx(df)
    print(f"input rows        : {len(df)}")
    print(f"written           : benchmark/fincad_input.csv")
    print(f"                    benchmark/fincad_input.xlsx (Inputs, Output_Template, Config)")
    print(f"                    benchmark/fincad_output_template.csv")


if __name__ == "__main__":
    main()
