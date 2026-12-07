"""Load the bond table CSV."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("Coupon (%)", "Maturity Date")  # the others (Issuer, CUSIP, Price, Rating) are optional
DATE_FORMAT = "%Y-%m-%d"  # the table's maturities are ISO dates, e.g. 2031-05-13


def load_bonds(csv: str | Path) -> pd.DataFrame:
    """Read the bond table.

    Expected columns: Issuer, CUSIP, Coupon (%), Maturity Date, Price, Rating. Only
    `Coupon (%)` and `Maturity Date` are required; the others are optional, and
    bond_from_row() reads them when present.

    Args:
        csv: Path to the CSV file.

    Returns:
        A DataFrame where `Coupon (%)` is replaced by `Coupon`, a decimal
        (4.375 becomes 0.04375; a value written as "4.375%" is read the same way),
        and `Maturity Date` is parsed to `datetime.date`, so the other functions can
        use the rows directly.

    Raises:
        ValueError: If a required column is missing (the message lists them), a
            coupon is blank or not a number, or a maturity is not a YYYY-MM-DD date.
            The message names the row.
    """
    bonds = pd.read_csv(csv)
    bonds.columns = bonds.columns.str.strip()
    missing = [c for c in REQUIRED_COLUMNS if c not in bonds.columns]
    if missing:
        raise ValueError(f"{csv}: missing required column(s) {missing}; found {list(bonds.columns)}")

    # percent in the file, decimal everywhere else; "4.375%" is text, so strip the sign first
    raw_coupon = bonds.pop("Coupon (%)").astype(str).str.strip().str.removesuffix("%")
    coupon = pd.to_numeric(raw_coupon, errors="coerce")
    bad = bonds.index[coupon.isna()]
    if len(bad):
        row = int(bad[0]) + 2  # +2: the header line, and rows counted from 1
        raise ValueError(f"{csv}: coupon on row {row} is not a number: {raw_coupon.iloc[bad[0]]!r}")
    bonds["Coupon"] = coupon / 100

    # ISO format explicitly, so a stray or misspelt date fails instead of being guessed at
    maturity = pd.to_datetime(bonds["Maturity Date"], format=DATE_FORMAT, errors="coerce")
    bad = bonds.index[maturity.isna()]
    if len(bad):
        row = int(bad[0]) + 2
        raise ValueError(
            f"{csv}: maturity on row {row} is not a YYYY-MM-DD date: {bonds['Maturity Date'].iloc[bad[0]]!r}"
        )
    bonds["Maturity Date"] = maturity.dt.date
    return bonds
