"""Bond-level Bloomberg data: load and check the CSV, build the spread the engine uses, check prices, and compare credit measures.

The data is licensed Bloomberg data. It must never be committed or pushed to the repository,
and neither may any output written from it. See docs/bloomberg_data.md for how to get the data
and the layout the CSV must have.

Bloomberg quotes prices per 100 of face, yields in percent and spreads in basis points. This
module stores everything as decimals (prices stay per 100 of face).
"""

import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from bonds.bond import Bond
from bonds.tenor import years_to_maturity

from .curve import CURVE_TENORS, check_curve, curve_columns, curve_yield

FIELDS = ("px_bid", "px_ask", "px_last", "ytm", "zspread", "cds_5y")
REQUIRED_FIELDS = ("px_last", "ytm", "zspread", "cds_5y")  # used by the code; bid/ask may be NaN
EXPORT_FIELDS = {"PX_BID": "px_bid", "PX_ASK": "px_ask", "PX_LAST": "px_last",
                 "YLD_YTM_MID": "ytm", "Z_SPRD_MID": "zspread", "CDS_5Y": "cds_5y"}
EXPORT_SCALE = {"px_bid": 1, "px_ask": 1, "px_last": 1, "ytm": 100, "zspread": 10_000, "cds_5y": 10_000}
# Bloomberg gives prices per 100, YLD_YTM_MID in percent, Z_SPRD_MID and the CDS quote in bp; we store decimals.

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def expected_columns(prefix: str) -> list[str]:
    """Return the column names of the CSV for one bond.

    Args:
        prefix: The bond's column prefix, such as "att".

    Returns:
        ["date"] followed by f"{prefix}_{field}" for each field in FIELDS, in that order.
    """
    return ["date"] + [f"{prefix}_{f}" for f in FIELDS]


def load_bond_data(path: Path, prefix: str, periods: Mapping[str, tuple]) -> pd.DataFrame:
    """Read and check the Bloomberg CSV for one bond.

    Blank bid and ask cells are allowed. Every other field must be filled on every row, and
    nothing is filled in for missing values.

    Args:
        path: The CSV file, with the columns from expected_columns(prefix) and nothing else.
        prefix: The bond's column prefix, such as "att".
        periods: Period name -> a tuple whose first two entries are the start and end dates,
            "YYYY-MM-DD". Any further entries are ignored.

    Returns:
        A DataFrame indexed by date (a DatetimeIndex named "date") with the columns in FIELDS
        (prefix removed), as floats.

    Raises:
        ValueError: If the columns differ from expected_columns(prefix), a date is not in
            YYYY-MM-DD form, a date is duplicated or the dates are not strictly ascending, a
            required field is blank, the file has no rows, or the data does not cover a period.
    """
    raw = pd.read_csv(path)
    expected = expected_columns(prefix)
    missing = [c for c in expected if c not in raw.columns]
    extra = [c for c in raw.columns if c not in expected]
    if missing or extra:
        raise ValueError(f"{path}: columns must be exactly {expected}; missing {missing}, extra {extra}")
    if len(raw) == 0:
        raise ValueError(f"{path} has no data rows")

    date_text = raw["date"].astype(str)
    for i, text in date_text.items():
        ok = bool(_DATE_PATTERN.match(text))
        if ok:
            try:
                datetime.strptime(text, "%Y-%m-%d")
            except ValueError:
                ok = False
        if not ok:
            raise ValueError(f"{path}: row {i + 2} has date {text!r}; dates must be YYYY-MM-DD")
    dates = pd.to_datetime(date_text, format="%Y-%m-%d")

    duplicated = dates.duplicated(keep="first")
    if duplicated.any():
        first = dates[duplicated].iloc[0]
        raise ValueError(f"{path}: duplicate date {first:%Y-%m-%d}")
    steps = dates.diff()
    if (steps.dropna() <= pd.Timedelta(0)).any():
        bad = dates[1:][(steps.dropna() <= pd.Timedelta(0)).to_numpy()].iloc[0]
        raise ValueError(f"{path}: dates must be strictly ascending; {bad:%Y-%m-%d} is not after the row before it")

    values = {}
    for field in FIELDS:
        column = f"{prefix}_{field}"
        try:
            values[field] = pd.to_numeric(raw[column], errors="raise").astype(float).to_numpy()
        except ValueError as err:
            raise ValueError(f"{path}: column {column} has a value that is not a number ({err})") from err

    for field in REQUIRED_FIELDS:
        column = f"{prefix}_{field}"
        blank = np.isnan(values[field])
        if blank.any():
            first = dates[blank].iloc[0]
            raise ValueError(f"{path}: required column {column} is blank on {first:%Y-%m-%d}")

    first_date, last_date = dates.iloc[0], dates.iloc[-1]
    for name, bounds in periods.items():
        start, end = pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1])
        if first_date > start:
            raise ValueError(f"{path}: data starts on {first_date:%Y-%m-%d}, after period {name!r} starts on {start:%Y-%m-%d}")
        if last_date < end:
            raise ValueError(f"{path}: data ends on {last_date:%Y-%m-%d}, before period {name!r} ends on {end:%Y-%m-%d}")

    out = pd.DataFrame(values, index=pd.DatetimeIndex(dates, name="date"))
    return out


def resolve_spread_source(source: str, path: Path) -> str:
    """Choose the spread source, falling back to the proxy when the Bloomberg file is missing.

    Args:
        source: "bloomberg" or "proxy".
        path: The Bloomberg CSV the "bloomberg" source reads.

    Returns:
        "proxy" if `source` is "bloomberg" but `path` does not exist (a one-line notice is
        printed), otherwise `source` unchanged.

    Raises:
        ValueError: If `source` is neither "bloomberg" nor "proxy".
    """
    if source not in ("bloomberg", "proxy"):
        raise ValueError(f"spread source must be 'bloomberg' or 'proxy', got {source!r}")
    if source == "bloomberg" and not Path(path).exists():
        print(f"Bloomberg file {path} not found; using the proxy spread instead (see docs/bloomberg_data.md).")
        return "proxy"
    return source


def align_to_market(data: pd.DataFrame, market: pd.DataFrame, periods: Mapping[str, tuple]) -> pd.DataFrame:
    """Keep only the dates that are in both the Bloomberg data and the market calendar.

    Nothing is filled. A market day inside a period that has no Bloomberg row is reported, not
    created.

    Args:
        data: Output of load_bond_data().
        market: Market data from load_market_data(), indexed by date.
        periods: Period name -> a tuple whose first two entries are the start and end dates.

    Returns:
        `data` restricted to the dates that are also in the market index.
    """
    market_index = market.index
    lo, hi = market_index[0], market_index[-1]
    inside = (data.index >= lo) & (data.index <= hi)
    in_calendar = data.index.isin(market_index)
    outside = int((~inside).sum())
    gap = int((inside & ~in_calendar).sum())
    print(f"Bloomberg data: {len(data)} days; {outside} outside the market data window "
          f"({lo:%Y-%m-%d} to {hi:%Y-%m-%d}) and {gap} inside it but not in the market calendar "
          f"are dropped (not forward-filled)")

    missing = set()
    for bounds in periods.values():
        window = market_index[(market_index >= pd.Timestamp(bounds[0])) & (market_index <= pd.Timestamp(bounds[1]))]
        missing.update(window[~window.isin(data.index)])
    if missing:
        print(f"Bloomberg data: {len(missing)} market day(s) inside the periods have no Bloomberg row")

    return data.loc[in_calendar]


def curve_spread(market: pd.DataFrame, ytm: pd.Series, maturity, curve_series, name: str) -> pd.Series:
    """Return the spread over the Treasury curve that makes the engine's yield equal the bond's yield.

    On each date, the Treasury yield is read off the curve at the bond's remaining maturity, and
    the spread is the bond's yield minus that Treasury yield. The engine prices the bond at the
    curve yield plus this spread, so its yield equals `ytm` on these days.

    This only holds if the HedgeConfig used with this spread has the same `curve_series`. With
    curve_series=None the engine prices the bond at the flat tsy + spread instead, so its yield
    does not equal `ytm`.

    This is NOT the Bloomberg Z-spread, which is measured off a different curve.

    Args:
        market: Market data with the curve columns from curve_columns(curve_series), indexed by date.
        ytm: The bond's yield as decimals, indexed by date.
        maturity: The bond's maturity date, such as "2029-03-01".
        curve_series: FRED ids of the curve points, such as DEFAULT_CURVE.
        name: The name of the returned series.

    Returns:
        A Series named `name` on market.index, as decimals. Dates with no yield are NaN.

    Raises:
        ValueError: If the curve series is invalid, the market data lacks a curve column, a curve
            value is NaN on a date that has a yield, or the bond has matured before a date in `ytm`.
    """
    ids = check_curve(curve_series)
    tenors = [CURVE_TENORS[s] for s in ids]
    cols = curve_columns(ids)
    missing = [c for c in cols if c not in market.columns]
    if missing:
        raise ValueError(f"market data has no curve column {missing}; load it with curve_series={list(ids)}")
    spread = pd.Series(np.nan, index=market.index, name=name)
    for day in ytm.index:
        if day not in market.index or pd.isna(ytm[day]):
            continue
        yields = [float(market.at[day, c]) for c in cols]
        nan_cols = [c for c, y in zip(cols, yields) if np.isnan(y)]
        if nan_cols:
            raise ValueError(f"curve column(s) {nan_cols} is NaN on {pd.Timestamp(day):%Y-%m-%d}, "
                             f"which has a yield; the spread cannot be formed on that day")
        treasury = curve_yield(yields, tenors, years_to_maturity(maturity, day))
        spread.at[day] = float(ytm[day]) - treasury
    return spread


def accrued_interest(bond: Bond, date) -> float:
    """Return the interest accrued on the bond since the last coupon, in the units of `bond.face`.

    Delegates to Bond.accrued_interest (see bonds.accrual). The previous and next coupon dates
    come from the same real coupon calendar as Bond.cash_flows(): maturity minus k * 12/freq
    months, each counted from maturity, so end-of-month maturities do not drift. The accrual uses
    the US 30/360 day count from the previous coupon to `date`, over the 30/360 count of the whole
    period, which matches the US corporate convention and Bloomberg's basis.

    A coupon falling on `date` is already paid, so the accrual is 0 on that day. Because the
    cash flows keep a coupon until its own date, clean = dirty - accrued holds on every day.

    Args:
        bond: The bond. Its maturity must be a date.
        date: The valuation date, such as "2023-03-01".

    Returns:
        The accrued interest as a float, in the units of `bond.face`. Zero on a coupon date, and
        for a date on or after maturity. Never more than one full coupon.
    """
    return bond.accrued_interest(date)


def clean_price(out: pd.DataFrame, bond: Bond) -> pd.Series:
    """Return the model's clean price per 100 of face, dirty value less accrued interest.

    Args:
        out: Results from HedgeSimulation.run() with a `value` column (the dirty bond value).
        bond: The bond that `out` values.

    Returns:
        A Series named "model_clean" on out.index, per 100 of face.
    """
    values = [
        (float(out.at[day, "value"]) - accrued_interest(bond, day)) / bond.face * 100
        for day in out.index
    ]
    return pd.Series(values, index=out.index, name="model_clean")


def price_check(results: Mapping[str, pd.DataFrame], data: pd.DataFrame, bond: Bond,
                flag_points: float = 0.25) -> pd.DataFrame:
    """Compare the model's clean price with Bloomberg's PX_LAST, period by period.

    Only days with a positive model value that also have a Bloomberg row are compared. Errors are
    reported in full, never clipped. A period is flagged when its largest absolute error is above
    `flag_points`. Each flagged period prints a one-line warning.

    Args:
        results: Period -> results from run_period() for this bond.
        data: Output of load_bond_data() (or align_to_market()) with a `px_last` column.
        bond: The bond that `results` values.
        flag_points: The error, in price points per 100, above which a period is flagged.

    Returns:
        A DataFrame indexed by "period" with the columns n_days, mean_abs_error, max_abs_error
        (price points per 100), max_error_date ("YYYY-MM-DD") and flagged (bool).
    """
    rows = []
    for period, out in results.items():
        usable = out.index[(out["value"] > 0).to_numpy() & out.index.isin(data.index)]
        n_days = len(usable)
        if n_days == 0:
            print(f"Warning: {period}: no day with a positive model value and a Bloomberg row; nothing compared.")
            rows.append({"period": period, "n_days": 0, "mean_abs_error": np.nan,
                         "max_abs_error": np.nan, "max_error_date": None, "flagged": False})
            continue
        model = clean_price(out.loc[usable], bond)
        error = (model - data.loc[usable, "px_last"]).abs()
        worst = error.idxmax()
        max_error = float(error.max())
        flagged = max_error > flag_points
        if flagged:
            print(f"Warning: {period}: model clean price differs from Bloomberg PX_LAST by up to "
                  f"{max_error:.3f} points on {worst:%Y-%m-%d}; check day count (30/360 vs actual), "
                  f"accrued interest and settlement (T+2/T+1 vs trade date).")
        rows.append({"period": period, "n_days": n_days, "mean_abs_error": float(error.mean()),
                     "max_abs_error": max_error, "max_error_date": f"{worst:%Y-%m-%d}", "flagged": flagged})
    return pd.DataFrame(rows).set_index("period")


def credit_compare(data: pd.DataFrame, spread: pd.Series) -> pd.DataFrame:
    """Put the engine's spread next to Bloomberg's Z-spread and 5-year CDS, all in decimals.

    The CDS is for comparison only. It is never fed to the engine.

    Args:
        data: Output of load_bond_data() or align_to_market(), with `zspread` and `cds_5y` columns.
        spread: The spread the engine uses, indexed by date (e.g. from curve_spread()).

    Returns:
        A DataFrame indexed by date with the columns engine_spread (spread on data's dates),
        zspread, cds_5y, and basis (zspread minus cds_5y).
    """
    out = pd.DataFrame(index=data.index)
    out["engine_spread"] = spread.reindex(data.index)
    out["zspread"] = data["zspread"]
    out["cds_5y"] = data["cds_5y"]
    out["basis"] = out["zspread"] - out["cds_5y"]
    return out


def _export_numbers(series: pd.Series, column: str) -> pd.Series:
    """Turn one Bloomberg export column into floats, with blanks and "#N/A" texts as NaN.

    Args:
        series: The raw column.
        column: The column's name, used in the error message.

    Returns:
        The column as floats.

    Raises:
        ValueError: If a value is neither a number nor blank or "#N/A", naming the value.
    """
    def cleaned(value):
        """Return the value as text, or NaN for blanks and #N/A texts."""
        if pd.isna(value):
            return np.nan
        text = str(value).strip()
        if text == "" or text.upper().startswith("#N/A"):
            return np.nan
        return text

    texts = series.map(cleaned)
    try:
        return pd.to_numeric(texts, errors="raise").astype(float)
    except (ValueError, TypeError) as err:
        for value in texts.dropna():
            try:
                float(value)
            except (ValueError, TypeError):
                raise ValueError(f"column {column} has a value that is not a number: {value!r}") from err
        raise


def format_bloomberg_export(raw: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Turn a Bloomberg export into the CSV layout that load_bond_data() reads.

    Blank cells and "#N/A" texts (such as "#N/A N/A") become NaN. Any other text that is not a
    number raises an error naming the column and value; nothing is coerced silently. Rows where
    every required field is blank (non-trading rows that an Excel BDH query can produce) are
    dropped. Entirely blank rows (Excel trailing commas) are dropped before the date is read. Rows
    where both the bond price and the yield are blank are dropped, with a printed count: the bond
    market was closed (for example a US holiday) while the CDS still quoted. Gaps are not filled.

    A numeric date column is read as an Excel serial day number (days since 1899-12-30). Any other
    date column is parsed by pandas.

    Args:
        raw: The export, with a "date" column and the keys of EXPORT_FIELDS as columns, in
            Bloomberg units.
        prefix: The bond's column prefix, such as "att".

    Returns:
        A DataFrame with the columns of expected_columns(prefix), sorted by date ascending. Dates
        are "YYYY-MM-DD" strings. Values are decimals (prices per 100 of face).

    Raises:
        ValueError: If a column in EXPORT_FIELDS or "date" is missing, a date cannot be read, or
            a value is neither a number nor blank or "#N/A".
    """
    missing = [c for c in ["date", *EXPORT_FIELDS] if c not in raw.columns]
    if missing:
        raise ValueError(f"the Bloomberg export is missing columns {missing}")
    raw = raw.dropna(how="all")  # Excel trailing-comma rows are entirely blank
    if pd.api.types.is_numeric_dtype(raw["date"]):
        dates = pd.to_datetime(raw["date"], unit="D", origin="1899-12-30")
    else:
        dates = pd.to_datetime(raw["date"])
    if dates.isna().any():
        raise ValueError("the Bloomberg export has a blank date")
    table = pd.DataFrame({"_date": dates.to_numpy()})
    for field_key, field in EXPORT_FIELDS.items():
        numbers = _export_numbers(raw[field_key], field_key)
        table[f"{prefix}_{field}"] = (numbers / EXPORT_SCALE[field]).to_numpy()
    closed = table[f"{prefix}_px_last"].isna() & table[f"{prefix}_ytm"].isna()
    if closed.any():  # bond market closed (e.g. a US holiday) while the CDS still quoted
        print(f"Bloomberg export: {int(closed.sum())} row(s) with no bond price and no yield are dropped "
              f"(bond market closed)")
        table = table.loc[~closed]
    required = [f"{prefix}_{f}" for f in REQUIRED_FIELDS]
    table = table.dropna(subset=required, how="all")
    table = table.sort_values("_date", kind="stable")
    table.insert(0, "date", table.pop("_date").dt.strftime("%Y-%m-%d"))
    return table[expected_columns(prefix)].reset_index(drop=True)
