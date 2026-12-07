"""Market data for the hedge simulation: FRED yields and spreads, and the Yahoo futures price.

The downloaded data is cached as CSV, so later runs do not call FRED or Yahoo.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from fred.fred_api import clean_dataset, get_dataset

from .curve import DEFAULT_CURVE, check_curve, curve_columns

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
RESERVED_COLUMNS = ("tsy", "rf", "fut")  # column names load_market_data uses for its own series
DEFAULT_RF_SERIES = "DGS3MO"  # rf_series default; other values go in the cache name
RECENT_DAYS = 10  # an end this close to today (or later) may still be growing, so its cache can expire
STALE_BUSINESS_DAYS = 3  # a cache this many business days behind min(end, today) is downloaded again


def _today() -> pd.Timestamp:
    """Return today's date at midnight. A separate function so tests can set a fake today."""
    return pd.Timestamp.today().normalize()


def _last_complete_date(raw: pd.DataFrame, columns: Sequence[str]) -> pd.Timestamp | None:
    """Return the last date on which every column is non-NaN, or None if there is no such date.

    A row where Yahoo has a close but a FRED column is still missing is not a complete day, so it
    does not count as the cache's end.

    Args:
        raw: The cached data, indexed by date.
        columns: The columns that must all be non-NaN.

    Returns:
        The last complete date, or None.
    """
    complete = raw.dropna(subset=list(columns))
    return None if complete.empty else pd.Timestamp(complete.index.max())


def _cache_is_stale(raw: pd.DataFrame, end: str, columns: Sequence[str] | None = None) -> bool:
    """Return True when a recent window's cache ends too long before the data should.

    Only an end within RECENT_DAYS of today, or after it, can still be growing, so only those
    caches expire. The cache's end is its last date where every column in `columns` is non-NaN
    (see _last_complete_date), so a day with a missing FRED value does not count. The cache is
    stale when that date is more than STALE_BUSINESS_DAYS business days before min(end, today),
    or when there is no complete day at all. Older windows never expire. An end that is not a
    date (such as a test label) is treated as an old window.

    Args:
        raw: The cached data, indexed by date.
        end: The last date asked for, "YYYY-MM-DD".
        columns: The columns that must all be non-NaN for a day to count. None means every column.

    Returns:
        True if the cache should be downloaded again.
    """
    try:
        end_ts = pd.Timestamp(end)
    except (ValueError, TypeError):
        return False
    today = _today()
    if end_ts < today - pd.Timedelta(days=RECENT_DAYS):
        return False
    last = _last_complete_date(raw, list(raw.columns) if columns is None else columns)
    if last is None:
        return True
    ref = min(end_ts, today)
    return int(np.busday_count(last.date(), ref.date())) > STALE_BUSINESS_DAYS


def _download_futures(futures_ticker: str, start: str, end: str) -> pd.Series:
    """Download the futures' daily closes from Yahoo.

    A one-row result stays a Series (squeeze() would turn it into a scalar), and an empty
    result is an error, not an empty column.

    Args:
        futures_ticker: Yahoo ticker, such as "ZF=F".
        start: First date, "YYYY-MM-DD".
        end: Last date, "YYYY-MM-DD". Yahoo's end is exclusive, so one day is added.

    Returns:
        The closes as a float Series named `fut`, indexed by naive dates.

    Raises:
        ValueError: If Yahoo returns no rows for the ticker.
    """
    import yfinance as yf  # imported here: only a download needs it, so cached runs do not

    yahoo_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    closes = yf.download(futures_ticker, start=start, end=yahoo_end, auto_adjust=False, progress=False)["Close"]
    if isinstance(closes, pd.DataFrame):
        closes = closes.iloc[:, 0]  # one ticker gives one column
    if not isinstance(closes, pd.Series) or closes.empty:
        raise ValueError(f"Yahoo returned no closes for {futures_ticker} from {start} to {end}")
    fut = closes.astype(float)
    fut.index = pd.to_datetime(fut.index).tz_localize(None)
    return fut.rename("fut")


def _spread_ids(spread_series: str | Sequence[str]) -> list[str]:
    """Return the spread series ids as a list, with duplicates removed and order kept.

    Args:
        spread_series: One FRED series id, or a sequence of them.

    Returns:
        The unique ids in the order first given.

    Raises:
        ValueError: If no id is given, an id is empty, or an id clashes with a column
            name the data uses (tsy, rf, fut).
    """
    ids = [spread_series] if isinstance(spread_series, str) else list(spread_series)
    ids = list(dict.fromkeys(ids))  # a repeated id is one column, so keep the first
    if not ids or not all(isinstance(sid, str) and sid for sid in ids):
        raise ValueError(f"spread_series needs at least one FRED series id, got {spread_series!r}")
    for sid in ids:
        if sid in RESERVED_COLUMNS:
            raise ValueError(f"spread series {sid!r} clashes with a column the data uses {RESERVED_COLUMNS}")
    return ids


def load_market_data(
    start: str,
    end: str,
    spread_series: str | Sequence[str],
    treasury_series: str = "DGS5",
    futures_ticker: str = "ZF=F",
    rf_series: str = DEFAULT_RF_SERIES,
    curve_series: Sequence[str] | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return the market data the simulation needs, one row per trading day.

    The downloaded data is cached in `cache_dir`, so later runs do not call FRED
    or Yahoo. A window that ends within 10 days of today (or later) is downloaded
    again when its cache stops more than 3 business days before min(end, today), since
    recent data is still arriving; older windows always use the cache. rf is the 3-month
    Treasury bill yield, used as the risk-free rate.
    curve_series adds the Treasury curve used to price each bond at its remaining
    maturity (see sim.curve).

    FRED follows US federal holidays and CME follows its own, so some days are
    missing from one source. Only the days present in both FRED and Yahoo are
    kept, as in scripts/sims/1msimulation.py, so nothing is forward-filled. The count
    of missing days per column is printed first.

    Args:
        start: First date, "YYYY-MM-DD".
        end: Last date, "YYYY-MM-DD".
        spread_series: FRED ids of the spread series (e.g. "BAA10Y"). Each becomes a
            column named by its id. Repeated ids are kept once. Order matters for
            the cache name: the same ids in another order use another file.
        treasury_series: FRED Treasury yield series, stored in column `tsy`.
        futures_ticker: Yahoo ticker of the futures continuous series.
        rf_series: FRED series for the risk-free rate, stored in column `rf`. Only
            a non-default value is part of the cache name.
        curve_series: FRED ids of the Treasury curve points (e.g. DEFAULT_CURVE), each
            stored in column `curve_<id>`. None (the default) loads no curve. Sorted and
            de-duplicated by check_curve. The cache name holds "curve_" for DEFAULT_CURVE
            and the ids otherwise.
        cache_dir: Folder for the cached CSV.
        refresh: Download again even if a cached file exists.

    Returns:
        A DataFrame indexed by date with columns tsy, rf (decimals), fut (futures
        price), one column per spread series named by its FRED id (decimals), and
        one column per curve point if curve_series is given. Provenance is in
        `df.attrs`: `treasury_series`, `futures_ticker`, `rf_series` (the arguments
        as given), `spread_series` (the unique ids as a list) and `curve_series`
        (the checked ids as a list, or None when no curve was loaded).

    Raises:
        ValueError: If no valid spread series id is given, curve_series is invalid
            (see check_curve), a cached file lacks a needed column (for example a
            legacy `oas` file asked for two spreads, or a cache without the curve),
            or more than half the days would be dropped. Pass refresh=True to
            download again; for the last case, use a shorter window or another series.
    """
    spreads = _spread_ids(spread_series)
    curve_ids = None if curve_series is None else check_curve(curve_series)
    curve_cols = list(curve_columns(curve_ids)) if curve_ids else []
    ticker = futures_ticker.replace("=", "")  # "=" is not safe in file names
    curve_part = "" if curve_ids is None else ("curve_" if curve_ids == DEFAULT_CURVE else f"curve-{'-'.join(curve_ids)}_")
    rf_part = "" if rf_series == DEFAULT_RF_SERIES else f"rf{rf_series}_"
    cache = cache_dir / (f"sim_market_data_{treasury_series}_{'_'.join(spreads)}_{ticker}_"
                         f"{curve_part}{rf_part}{start}_{end}.csv")
    required = ["tsy", *spreads, *curve_cols, "rf", "fut"]
    raw = None
    if cache.exists() and not refresh:
        raw = pd.read_csv(cache, index_col=0, parse_dates=True)
        if "oas" in raw.columns and len(spreads) == 1:  # older caches stored the single spread as `oas`
            raw = raw.rename(columns={"oas": spreads[0]})
        missing = [col for col in required if col not in raw.columns]
        if missing:
            raise ValueError(f"cached file {cache.name} has no column {missing}; pass refresh=True to download it again")
        if _cache_is_stale(raw, end, required):
            last = _last_complete_date(raw, required)
            ends = "has no complete day" if last is None else f"ends {last:%Y-%m-%d} (last day with every column)"
            print(f"cache {cache.name} {ends}, more than {STALE_BUSINESS_DAYS} business "
                  f"days before the data should; downloading again")
            raw = None
    if raw is None:
        curve_map = {} if curve_ids is None else dict(zip(curve_cols, curve_ids))  # column -> FRED id
        fred = get_dataset({"tsy": treasury_series, "rf": rf_series, **{sid: sid for sid in spreads}, **curve_map},
                           start, end) / 100
        fut = _download_futures(futures_ticker, start, end)
        raw = pd.concat([fred, fut], axis=1)
        cache_dir.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache)

    n_raw = len(raw)
    missing = raw[required].isna().sum()  # missing values per column, before the dropna
    missing = missing[missing > 0]
    if not missing.empty:
        print("missing days: " + ", ".join(f"{col} {n}" for col, n in missing.items()))
    kept = raw.dropna(subset=required)  # days in both FRED and Yahoo, like 1msimulation's dropna()
    if len(kept) < n_raw / 2:  # more than half dropped
        worst = missing[missing == missing.max()].index.tolist()
        raise ValueError(
            f"more than half of {n_raw} days would be dropped; worst column(s): {', '.join(worst)} "
            f"({missing.max()} missing). Try a shorter window or another series (FRED's ICE BofA OAS "
            f"series now keep only 3 years)."
        )
    df = clean_dataset(kept)
    print(f"{len(df)} trading days in both FRED and Yahoo, {n_raw - len(df)} dropped")
    df.attrs["treasury_series"] = treasury_series  # set last: pandas operations can drop attrs
    df.attrs["futures_ticker"] = futures_ticker
    df.attrs["rf_series"] = rf_series
    df.attrs["spread_series"] = spreads
    df.attrs["curve_series"] = None if curve_ids is None else list(curve_ids)
    return df
