"""Build the Bloomberg data pack that Drew shares with the Lehigh Mountain Quants team.

The pack is one folder and a zip of it, written to share/. It holds a README, a human-readable
Excel workbook and CSV (prices per 100, yields in %, spreads in bp), and a machine/ folder with the
exact files the scripts read. The data is licensed Bloomberg data. The pack is for the team only:
never post it publicly or commit it to GitHub. share/ is git-ignored.

Usage (from the repo root):
    python scripts/data/make_bloomberg_share.py [--pulled-by NAME] [--pulled-on yyyy-mm-dd]

The input is data/processed/att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv, the engine-format file
written by scripts/data/format_bloomberg_export.py. The team numbers JSON
data/processed/finance_team_bloomberg_anchors.json is included when it exists. The CSV is checked with
sim.bloomberg.load_bond_data before anything is written. A missing or bad CSV prints a message and exits
with code 1.
"""

import argparse
import math
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from sim.backtest import load_team_numbers
from sim.bloomberg import load_bond_data

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "processed" / "att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv"
JSON_PATH = ROOT / "data" / "processed" / "finance_team_bloomberg_anchors.json"
SHARE_DIR = ROOT / "share"
PREFIX = "att"
PACK_NAME = "att_4p35_2029_bloomberg"
DAILY_NAME = "att_4p35_2029_daily"  # file stem of the human-readable .xlsx and .csv
LICENCE = ("Bloomberg data, licensed. Shared inside the Lehigh Mountain Quants project team only. "
           "Do not post publicly or commit to GitHub.")
NOT_RECORDED = "not recorded"

# File column, Bloomberg field, unit, plain-English meaning. Used by README, the Fields sheet.
FIELD_ROWS = [
    ("date", "trading day", "yyyy-mm-dd", "Day the prices and yields are for. Trading days only."),
    ("att_px_bid", "PX_BID", "per 100 face", "Clean bid price of the bond."),
    ("att_px_ask", "PX_ASK", "per 100 face", "Clean ask price of the bond. Blank on some days."),
    ("att_px_last", "PX_LAST", "per 100 face", "Clean last (composite) price of the bond."),
    ("att_ytm", "YLD_YTM_MID", "decimal (0.0512 = 5.12%)", "Yield to maturity, mid."),
    ("att_zspread", "Z_SPRD_MID", "decimal (0.0108 = 108 bp)", "Z-spread: spread over the Treasury curve, mid."),
    ("att_cds_5y", "CDS 5Y PX_LAST", "decimal (0.0050 = 50 bp)", "5-year senior USD CDS spread (credit default swap)."),
]
DAILY_COLUMNS = ["Date", "Bid price (per 100)", "Ask price (per 100)", "Last price (per 100, clean)",
                 "Yield to maturity (%)", "Z-spread (bp)", "5Y CDS (bp)"]
FIELD_COLUMNS = ["File column", "Bloomberg field", "Unit", "Meaning"]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line arguments.

    Args:
        argv: The arguments after the script name, or None to use sys.argv.

    Returns:
        A Namespace with `pulled_by` (str or None) and `pulled_on` (yyyy-mm-dd str or None).

    Raises:
        SystemExit: If --pulled-on is not a real yyyy-mm-dd date (argparse error).
    """
    parser = argparse.ArgumentParser(description="Build the Bloomberg data pack for the team.")
    parser.add_argument("--pulled-by", default=None, help="who pulled the data from the terminal")
    parser.add_argument("--pulled-on", default=None, type=_iso_date, help="date pulled, yyyy-mm-dd")
    return parser.parse_args(argv)


def _iso_date(text: str) -> str:
    """Check that `text` is a real date in yyyy-mm-dd form and return it unchanged.

    Args:
        text: The text from the command line.

    Returns:
        The same text.

    Raises:
        argparse.ArgumentTypeError: If the text is not a yyyy-mm-dd date.
    """
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise argparse.ArgumentTypeError(f"expected yyyy-mm-dd, got {text!r}")
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a real date: {text!r}") from exc
    return text


def to_percent(decimal: pd.Series) -> pd.Series:
    """Convert a decimal yield to percent (0.0512 -> 5.12).

    Args:
        decimal: Yields as decimals.

    Returns:
        The same yields in percent.
    """
    return decimal * 100


def to_bp(decimal: pd.Series) -> pd.Series:
    """Convert a decimal spread to basis points (0.0108 -> 108).

    Args:
        decimal: Spreads as decimals.

    Returns:
        The same spreads in basis points.
    """
    return decimal * 10_000


def daily_table(data: pd.DataFrame) -> pd.DataFrame:
    """Build the human-readable daily table from the checked bond data.

    Prices stay per 100 face, the yield becomes percent, the spreads become bp. Rounding is 3 decimals
    for prices and the yield in percent, 1 decimal for bp. Blank bid and ask stay blank.

    Args:
        data: The output of sim.bloomberg.load_bond_data(): DatetimeIndex "date" and the columns px_bid,
            px_ask, px_last (per 100), ytm, zspread and cds_5y (decimals).

    Returns:
        A DataFrame with the columns in DAILY_COLUMNS, one row per day.
    """
    return pd.DataFrame({
        "Date": pd.DatetimeIndex(data.index),
        "Bid price (per 100)": data["px_bid"].round(3).to_numpy(),
        "Ask price (per 100)": data["px_ask"].round(3).to_numpy(),
        "Last price (per 100, clean)": data["px_last"].round(3).to_numpy(),
        "Yield to maturity (%)": to_percent(data["ytm"]).round(3).to_numpy(),
        "Z-spread (bp)": to_bp(data["zspread"]).round(1).to_numpy(),
        "5Y CDS (bp)": to_bp(data["cds_5y"]).round(1).to_numpy(),
    })


def about_rows(start: str, end: str, rows: int, pulled_by: str, pulled_on: str,
               has_anchors: bool) -> list[tuple[str, str]]:
    """List the facts shown on the About sheet and at the top of README.txt.

    Args:
        start: First date in the data, yyyy-mm-dd.
        end: Last date in the data, yyyy-mm-dd.
        rows: Number of trading days.
        pulled_by: Who pulled the data, or NOT_RECORDED.
        pulled_on: The pull date, yyyy-mm-dd, or NOT_RECORDED.
        has_anchors: True if the team numbers JSON is in the pack.

    Returns:
        (item, detail) pairs in display order.
    """
    anchors = "included (Team anchors sheet and machine/ JSON)" if has_anchors else \
        "not included (no team numbers file when the pack was built)"
    return [
        ("Bond", "AT&T Inc 4.35% senior notes due 2029-03-01"),
        ("CUSIP", "00206RHJ4"),
        ("Pricing source", "Bloomberg BGN composite (security 00206RHJ4@BGN Corp)"),
        ("Date range", f"{start} to {end}, daily, trading days only"),
        ("Rows", str(rows)),
        ("Pulled by", pulled_by),
        ("Pulled on", pulled_on),
        ("Team anchors", anchors),
        ("Machine files", "machine/ folder: exact copies of the files the scripts read"),
        ("Licence", LICENCE),
    ]


def readme_text(about: list[tuple[str, str]], has_anchors: bool) -> str:
    """Write the README.txt text from the About facts, the field table and the repo steps.

    Args:
        about: The (item, detail) pairs from about_rows().
        has_anchors: True if the team numbers JSON is in the pack.

    Returns:
        The README text, with line endings as "\\n".
    """
    lines = ["AT&T Inc 4.35% senior notes due 2029 - Bloomberg daily data", ""]
    lines += [f"{item}: {detail}" for item, detail in about]
    lines += ["", "Fields (CSV column, Bloomberg field, unit, meaning):"]
    lines += [f"  {col} | {field} | {unit} | {meaning}" for col, field, unit, meaning in FIELD_ROWS]
    lines += ["", "Prices are clean prices per 100 face. Yields and spreads are decimals in the CSV",
              "(the Excel and CSV daily tables show percent and bp)."]
    lines += ["", "How to use it with the repo:"]
    files = "the two files in machine/" if has_anchors else "the file in machine/"
    lines += [f"  1. Copy {files} into data/processed/ with the same file names.",
              "  2. From the repo root run: python scripts/sims/finance_findings_bloomberg.py",
              "  The machine/ files are the exact files the scripts read. The other files are for reading only.",
              "", LICENCE, ""]
    return "\n".join(lines)


def _clean(value):
    """Turn a pandas or numpy value into one openpyxl can write. NaN becomes None (blank cell)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, "item"):
        return value.item()
    return value


def _write_table(ws, df: pd.DataFrame, start_row: int) -> int:
    """Write a DataFrame with a bold header row at `start_row`, dates as yyyy-mm-dd.

    Args:
        ws: The openpyxl worksheet.
        df: The table to write.
        start_row: The header row (1-based).

    Returns:
        The row number of the last data row written.
    """
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=start_row, column=j, value=str(col)).font = Font(bold=True)
    last = start_row
    for i, row in enumerate(df.astype(object).itertuples(index=False), start=start_row + 1):
        for j, value in enumerate(row, start=1):
            cell = ws.cell(row=i, column=j, value=_clean(value))
            if isinstance(cell.value, datetime):
                cell.number_format = "yyyy-mm-dd"
        last = i
    return last


def _fit_widths(ws, max_width: int = 70) -> None:
    """Set each column's width to fit its longest text, capped at `max_width`."""
    widths: dict[int, int] = {}
    for row in ws.iter_rows():
        for cell in row:
            if cell.value is not None:
                widths[cell.column] = max(widths.get(cell.column, 0), len(str(cell.value)))
    for col, width in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = min(max(width + 2, 10), max_width)


def anchors_tables(periods: dict, reported: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn the team numbers into two tables: the periods (spread in bp) and the reported results.

    Args:
        periods: Period name -> (start, end, anchor_date, anchor_spread as a decimal).
        reported: Period name -> {metric: value}, as the team reported them.

    Returns:
        (periods table, reported table). The reported values keep the team's units.
    """
    period_rows = [(name, start, end, anchor_date, round(spread * 10_000, 1))
                   for name, (start, end, anchor_date, spread) in periods.items()]
    periods_df = pd.DataFrame(period_rows, columns=["Period", "Start", "End", "Anchor date",
                                                    "Anchor spread (bp)"])
    reported_rows = [(name, metric, value)
                     for name, metrics in reported.items() for metric, value in metrics.items()]
    reported_df = pd.DataFrame(reported_rows, columns=["Period", "Metric", "Value (as reported)"])
    return periods_df, reported_df


def write_workbook(path: Path, about: list[tuple[str, str]], daily: pd.DataFrame,
                   anchors: tuple[pd.DataFrame, pd.DataFrame] | None) -> None:
    """Write the Excel workbook: About, Daily data, Fields and (optionally) Team anchors.

    Args:
        path: Where to write the .xlsx file.
        about: The (item, detail) pairs for the About sheet.
        daily: The table from daily_table().
        anchors: (periods table, reported table) from anchors_tables(), or None to skip the sheet.
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "About"
    _write_table(ws, pd.DataFrame(about, columns=["Item", "Detail"]), 1)
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    _fit_widths(ws, max_width=90)

    ws = wb.create_sheet("Daily data")
    _write_table(ws, daily, 1)
    ws.freeze_panes = "A2"
    _fit_widths(ws)

    ws = wb.create_sheet("Fields")
    _write_table(ws, pd.DataFrame(FIELD_ROWS, columns=FIELD_COLUMNS), 1)
    _fit_widths(ws)

    if anchors is not None:
        periods_df, reported_df = anchors
        ws = wb.create_sheet("Team anchors")
        ws.cell(row=1, column=1, value="Periods (spread in bp)").font = Font(bold=True)
        end_periods = _write_table(ws, periods_df, 2)
        label_row = end_periods + 2
        ws.cell(row=label_row, column=1, value="Reported results (team units)").font = Font(bold=True)
        _write_table(ws, reported_df, label_row + 1)
        _fit_widths(ws)
    wb.save(path)


def build_pack(csv_path: Path, json_path: Path, share_dir: Path, pulled_by: str | None,
               pulled_on: str | None) -> Path:
    """Check the Bloomberg CSV, write the pack folder and zip it.

    Args:
        csv_path: The engine-format CSV (sim.bloomberg.load_bond_data format).
        json_path: The team numbers JSON. If it is missing, the pack has no Team anchors.
        share_dir: The folder that gets the pack folder and its zip.
        pulled_by: Who pulled the data, or None for "not recorded".
        pulled_on: The pull date (yyyy-mm-dd), or None for "not recorded".

    Returns:
        The path of the zip file.

    Raises:
        ValueError: If the CSV fails sim.bloomberg.load_bond_data, or the team numbers JSON is bad.
    """
    periods, reported, is_placeholder = load_team_numbers(json_path)
    data = load_bond_data(csv_path, PREFIX, periods)
    start = data.index.min().strftime("%Y-%m-%d")
    end = data.index.max().strftime("%Y-%m-%d")
    has_anchors = not is_placeholder

    folder = share_dir / f"{PACK_NAME}_{start}_{end}"
    zip_path = share_dir / f"{folder.name}.zip"
    if folder.exists():
        shutil.rmtree(folder)  # our own generated folder: clear stale files from an older build
    zip_path.unlink(missing_ok=True)
    (folder / "machine").mkdir(parents=True)

    about = about_rows(start, end, len(data), pulled_by or NOT_RECORDED, pulled_on or NOT_RECORDED,
                       has_anchors)
    daily = daily_table(data)
    daily.to_csv(folder / f"{DAILY_NAME}.csv", index=False, date_format="%Y-%m-%d")
    anchors = anchors_tables(periods, reported) if has_anchors else None
    write_workbook(folder / f"{DAILY_NAME}.xlsx", about, daily, anchors)
    (folder / "README.txt").write_text(readme_text(about, has_anchors), encoding="utf-8")

    shutil.copy2(csv_path, folder / "machine" / csv_path.name)
    if has_anchors:
        shutil.copy2(json_path, folder / "machine" / json_path.name)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(folder.parent).as_posix())
    return zip_path


def main(argv: list[str] | None = None) -> int:
    """Run the script: parse the arguments, build the pack, print where it went.

    The paths are read at call time, so tests can point them at tmp_path.

    Args:
        argv: The arguments after the script name, or None to use sys.argv.

    Returns:
        0 on success, 1 if the CSV is missing or fails the checks.
    """
    args = parse_args(argv)
    if not CSV_PATH.exists():
        print(f"CSV not found: {CSV_PATH}. Run scripts/data/format_bloomberg_export.py first.",
              file=sys.stderr)
        return 1
    try:
        zip_path = build_pack(CSV_PATH, JSON_PATH, SHARE_DIR, args.pulled_by, args.pulled_on)
    except ValueError as exc:
        print(f"Bloomberg data failed the checks: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
