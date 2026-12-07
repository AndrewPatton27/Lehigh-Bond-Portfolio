"""Turn a CSV saved from the Bloomberg Excel add-in sheet into the CSV the AT&T sims read.

The export is licensed Bloomberg data. Never commit it or the formatted CSV. See docs/bloomberg_data.md
for which fields to pull and how to save the sheet. The conversion (percent to decimal, bp to decimal,
per-100 prices, date format, dropped non-trading rows) is done by `sim.bloomberg.format_bloomberg_export`.
The result is written to a temporary file and checked with `sim.bloomberg.load_bond_data` first; only a
valid file replaces the output. A bad export prints `Export not valid: ...` and exits with code 1; a missing
export or a locked output prints `Export failed: ...` and exits with code 1.

Usage:
    python scripts/data/format_bloomberg_export.py <export.csv> [<out.csv>]

The default output is data/processed/att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv in the repo root.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from sim.bloomberg import format_bloomberg_export, load_bond_data

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "processed" / "att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv"
PREFIX = "att"
# The same periods as scripts/sims/finance_findings_bloomberg.py, used only to check coverage.
PERIODS_FOR_CHECK = {
    "2022": ("2022-01-03", "2022-12-30"),
    "Jan-Jun 2020": ("2020-01-02", "2020-06-30"),
    "March 2020": ("2020-03-02", "2020-03-31"),
}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line arguments.

    Args:
        argv: The arguments after the script name, or None to use sys.argv.

    Returns:
        A Namespace with `export` (the Bloomberg CSV) and `out` (the formatted CSV path).
    """
    parser = argparse.ArgumentParser(description="Format a Bloomberg export for the AT&T sims.")
    parser.add_argument("export", type=Path, help="CSV saved from the Bloomberg Excel add-in sheet")
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT_OUT, help=f"output CSV (default {DEFAULT_OUT})")
    return parser.parse_args(argv)


def write_formatted(export: Path, out: Path) -> int:
    """Format the export, check it in a temp file, then move it to `out`.

    The check runs before the target is touched, so a bad export never replaces a good file. The temp
    file is deleted when the check fails.

    Args:
        export: The Bloomberg export CSV, with a date column and the EXPORT_FIELDS columns.
        out: Where to write the formatted CSV. Its folder is created if needed.

    Returns:
        The number of rows written.

    Raises:
        ValueError: If the export is missing a required column, or the formatted file fails the checks.
    """
    formatted = format_bloomberg_export(pd.read_csv(export), PREFIX)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.csv")
    formatted.to_csv(tmp, index=False)
    try:
        check_formatted(tmp)
    except ValueError:
        tmp.unlink()
        raise
    tmp.replace(out)
    return len(formatted)


def check_formatted(out: Path) -> None:
    """Load the formatted CSV with the sim's checks, so a bad file fails here and not in the sim.

    Args:
        out: The formatted CSV written by write_formatted().

    Raises:
        ValueError: If the file fails any check in load_bond_data(), such as a gap or a NaN in a required field.
    """
    load_bond_data(out, PREFIX, PERIODS_FOR_CHECK)


def main(argv: list[str] | None = None) -> None:
    """Format the export, write the CSV, check it and print the result.

    An export that fails the checks prints one line and exits with code 1. A file error (missing
    export, target open in another program) also prints one line, exits with code 1, and removes
    the temp file if it is left behind.

    Args:
        argv: The command-line arguments, or None to use sys.argv.
    """
    args = parse_args(argv)
    try:
        rows = write_formatted(args.export, args.out)
    except ValueError as err:
        print(f"Export not valid: {err}")
        sys.exit(1)
    except OSError as err:
        args.out.with_suffix(".tmp.csv").unlink(missing_ok=True)
        print(f"Export failed: {err}")
        sys.exit(1)
    print(f"Wrote {rows} rows to {args.out}")


if __name__ == "__main__":
    main()
