"""Test the Finance team's AT&T hedge backtest and their rate and credit findings against FRED data.

What it tests:
- The backtest: a $10M face AT&T 4.35% bond due 2029-03-01, hedged with a short in the 10-year
  Treasury future (ZN), resized every 21 trading days, $9 per contract. Three periods (2022,
  Jan-Jun 2020, March 2020) are re-run and compared with the team's reported returns and
  hedge statistics.
- Fed target range, the September 2026 hike, the CPI and jobs/GDP yield moves, VIX and the
  investment-grade OAS in 2026.
- The default probability implied by a 100 bp spread with 40% recovery.

AT&T proxy caveat: the team used AT&T's own Bloomberg yield. We have no bond-level prices, so the
bond's spread is BAA10Y moved up or down so it equals AT&T's reported spread on an anchor date. The
day-to-day changes are Baa's. Results will differ most in March 2020, when AT&T's spread blew out
far more than Baa's. Two more proxy caveats:
- The Jan-Jun 2020 and March 2020 periods share one anchor date, which is inside the Jan-Jun window.
  It only sets the spread LEVEL (a constant shift); daily changes are Baa's, so there is no path
  look-ahead.
- BAA10Y is Baa minus the 10-year Treasury, and Moody's Baa is a long-maturity index. The bond is
  priced near the 7-year point, so changes in the 7s10s slope leak into the spread P&L.

Data: needs `FRED_API_KEY` in the repo root `.env`, and Yahoo for the futures prices, unless the
market data is already cached in `data/raw/`. The FRED checks are cached in `data/raw/` and refetched
when the cache is missing the last expected DGS10 date (see fred_checks()). If a refetch fails or brings no
newer data, the existing cache is used. A FRED failure with no cache prints a warning and the backtest
still runs.

Outputs in `outputs/sims/finance_findings/`: one folder per period (`sim_results.csv`, `pnl.png`,
`pnl_breakdown.png`), plus `backtest_comparison.csv`, `fred_checks.csv` and `default_check.csv`.
Run from anywhere with `python scripts/sims/finance_findings.py`.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from bonds.bond import Bond
from bonds.credit import implied_default_probability
from fred.fred_api import FredError, get_dataset
from sim import DEFAULT_CURVE, ZN, HedgeConfig, load_market_data, summarize
from sim.backtest import anchored_spread, backtest_table, load_team_numbers, run_period

# ---- settings: edit these ----------------------------------------------------------------------------
BOND = Bond("AT&T", 0.0435, "2029-03-01", face=10_000_000, cusip="00206RHJ4", rating="BBB")
FUTURES = ZN  # 10-year Treasury future, the one the team hedged with
REBALANCE_EVERY = 21  # trading days between hedge rebalances
COST_PER_CONTRACT = 9.0  # $ per contract traded, each side
CURVE_SERIES = DEFAULT_CURVE  # prices the bond at its remaining maturity off the Treasury curve
CONFIG = HedgeConfig(FUTURES, REBALANCE_EVERY, COST_PER_CONTRACT, curve_series=CURVE_SERIES)
# Proxy: the team used AT&T's own Bloomberg yield. We have no bond-level prices, so the bond's spread is
# BAA10Y moved up or down so it equals AT&T's reported spread on an anchor date (sim.backtest.anchored_spread).
# The anchor only sets the level (no path look-ahead). BAA10Y = Baa - 10Y, and the bond is priced near
# 7 years, so 7s10s slope moves leak into the spread P&L (see the module docstring).
SPREAD_SERIES = "BAA10Y"
PROXY_COLUMN = "ATT_PROXY"
ROOT = Path(__file__).resolve().parents[2]
# The periods, anchors and the team's reported numbers come from this JSON file. It holds licensed or
# team-internal numbers, so it is never committed. If it is missing, made-up placeholders are used.
TEAM_NUMBERS_FILE = ROOT / "data" / "processed" / "finance_team_bloomberg_anchors.json"
# PERIODS: period name -> (start, end, anchor date, spread on the anchor date as a decimal).
# REPORTED: period name -> {metric: the team's value as a decimal}. PLACEHOLDER: True if the file is missing.
PERIODS, REPORTED, PLACEHOLDER = load_team_numbers(TEAM_NUMBERS_FILE)
DATA_START, DATA_END = "2019-09-03", "2022-12-30"  # history before 2020 for the 60-day futures DV01 regression
FRED_START, FRED_END = "2026-01-01", "2026-12-05"
FRED_IDS = ("DGS5", "DGS10", "VIXCLS", "BAMLC0A0CM", "DFEDTARL", "DFEDTARU")

OUTPUT_DIR = ROOT / "outputs" / Path(__file__).parent.name / Path(__file__).stem
FRED_CACHE = ROOT / "data" / "raw" / f"finance_findings_fred_{FRED_START}_{FRED_END}.csv"
# Tolerances: FRED yields and OAS are in percent, so 1 bp is 0.01. VIX is in index points.
BP_TOL = 1.0  # bp, for dDGS changes
PCT_TOL = 0.01  # percentage points, for yields and OAS levels (1 bp)
VIX_TOL = 0.01
VIX_PCT_TOL = 0.05  # 5 percentage points on the day's % change (the team said "~70%"; our call)
# Reference rates from the team's notes (decimals). Printed only, not matched.
SP_BBB_5Y_DEFAULT = 0.0136
SP_SPEC_GRADE_5Y_DEFAULT = 0.1364
TEAM_DEFAULT_PROB = 0.080  # 5Y default implied by 100 bp, 40% recovery, as the team reported
# ------------------------------------------------------------------------------------------------------


def _row(finding: str, item: str, team_value, our_value, match) -> dict:
    """Build one check row for fred_checks() and default_check().

    Args:
        finding: The team's finding being checked, such as "CPI 2026-11-10".
        item: What is compared, such as "dDGS5, bp".
        team_value: The team's reported value, in the same units as `our_value`.
        our_value: Our value from the data, or NaN if it is missing.
        match: True or False if the check has a pass/fail rule, or None if it is printed only.

    Returns:
        A dict with keys finding, item, team_value, our_value and match.
    """
    return {"finding": finding, "item": item, "team_value": team_value, "our_value": our_value, "match": match}


def _within(ours, team: float, tol: float) -> bool:
    """Check that our value is within a tolerance of the team's value.

    Args:
        ours: Our value. May be NaN or None.
        team: The team's value.
        tol: The allowed absolute difference, in the same units as `ours`.

    Returns:
        True if `ours` is a number and |ours - team| <= tol (with a 1e-9 float margin). NaN is not a match.
    """
    return bool(pd.notna(ours) and abs(ours - team) <= tol + 1e-9)


def _latest(series: pd.Series) -> float:
    """Return the most recent value of a series, skipping missing days.

    Args:
        series: A numeric series indexed by date.

    Returns:
        The last non-missing value as a float, or NaN if the series has no values.
    """
    clean = series.dropna()
    return float(clean.iloc[-1]) if len(clean) else np.nan


def _value_on(series: pd.Series, date: str) -> float:
    """Return a series' value on one date.

    Args:
        series: A numeric series indexed by date.
        date: The date to look up, such as "2026-11-05".

    Returns:
        The value on that date as a float, or NaN if the date is missing or has no value.
    """
    clean = series.dropna()
    return float(clean.loc[pd.Timestamp(date)]) if pd.Timestamp(date) in clean.index else np.nan


def _pct_change_on(series: pd.Series, date: str) -> float:
    """Return a series' % change on one date, from the previous observation.

    Args:
        series: A numeric series indexed by date. Missing days are dropped first, so the previous
            observation is the last valid day before `date`.
        date: The date to measure, such as "2026-11-05".

    Returns:
        The change as a decimal (0.70 is +70%), or NaN if the date has no value or is the first one.
    """
    clean = series.dropna()
    stamp = pd.Timestamp(date)
    if stamp not in clean.index:
        return np.nan
    pos = clean.index.get_loc(stamp)
    if pos == 0:
        return np.nan
    return float(clean.iloc[pos] / clean.iloc[pos - 1] - 1)


def _bp_changes(data: pd.DataFrame, column: str) -> pd.Series:
    """Return the day-to-day change of a FRED percent yield, in bp.

    Args:
        data: The FRED frame, indexed by date.
        column: A yield column in percent, such as "DGS5".

    Returns:
        The change in bp, indexed by the day the change ends on. Only days where the series has a
        value are compared, so a missing day is skipped over.
    """
    clean = data[column].dropna()
    return clean.diff() * 100


def _expected_fred_end() -> pd.Timestamp:
    """Return the last DGS10 date the FRED cache should have.

    FRED publishes with about a one business day lag, so the newest value expected by FRED_END is the
    last bond-market business day on or before FRED_END minus one business day. Business days skip US
    federal holidays (USFederalHolidayCalendar), because the bond market is closed then and DGS10 has no
    value for them. With FRED_END = 2026-12-05 (a Saturday), that is 2026-12-04. With FRED_END = 2026-07-06,
    July 3 (the observed Independence Day) is skipped and the expected date is 2026-07-02.

    Returns:
        The expected last DGS10 date as a Timestamp.
    """
    bday = pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar())
    return bday.rollback(pd.Timestamp(FRED_END) - bday)


def _cache_is_fresh(data: pd.DataFrame) -> bool:
    """Check that a cached FRED frame has the DGS10 value expected by _expected_fred_end().

    Args:
        data: The cached FRED frame, indexed by date, with a DGS10 column.

    Returns:
        True if DGS10 has a value on or after the expected date. False if it has no values or its last
        value is earlier, such as a cache written before FRED published the last day.
    """
    last = _last_dgs10(data)
    return not pd.isna(last) and last >= _expected_fred_end()


def _last_dgs10(data: pd.DataFrame) -> pd.Timestamp:
    """Return the date of the last valid DGS10 value in a FRED frame.

    Args:
        data: A FRED frame indexed by date, with a DGS10 column.

    Returns:
        The last date with a DGS10 value, or pd.NaT if there is none.
    """
    clean = data["DGS10"].dropna()
    return clean.index.max() if len(clean) else pd.NaT


def fred_checks(refresh: bool = False) -> pd.DataFrame:
    """Check the team's 2026 rate, volatility and spread findings against FRED.

    The FRED data is cached in FRED_CACHE. The cache is refetched when `refresh` is True, or when it is
    not fresh (see _cache_is_fresh()), so a cache written before FRED published the last day is not reused.
    A refetch that fails, or that brings no DGS10 value later than the cache's, keeps the existing cache
    (it is not overwritten). A refetch error with no cache is re-raised. If FRED has still not published
    the expected date, a stale cache is refetched on each call but kept.
    Yields and OAS are in FRED's percent units. The CPI and release-day moves are in bp.

    Args:
        refresh: If True, fetch from FRED even if the cache exists and is fresh.

    Returns:
        One row per check with columns finding, item, team_value, our_value, match. A missing date
        gives our_value NaN and match False. The job and GDP rows list the candidate dates in
        our_value, and match is True if there is at least one candidate.

    Raises:
        FredError: If the data must be fetched, there is no cache, and FRED cannot be reached.
    """
    cached = pd.read_csv(FRED_CACHE, index_col=0, parse_dates=True) if FRED_CACHE.exists() else None
    if not refresh and cached is not None and _cache_is_fresh(cached):
        data = cached
    else:
        try:
            fetched = get_dataset({sid: sid for sid in FRED_IDS}, FRED_START, FRED_END)
        except Exception as err:  # FRED down, or a column missing: keep the old cache if there is one
            if cached is None:
                raise
            print(f"Warning: FRED refetch failed ({type(err).__name__}: {err}); using the existing cache "
                  f"{FRED_CACHE.name}")
            data = cached
        else:
            cache_last = _last_dgs10(cached) if cached is not None else pd.NaT
            fetched_last = _last_dgs10(fetched)
            if not pd.isna(cache_last) and (pd.isna(fetched_last) or fetched_last <= cache_last):
                print(f"FRED refetch has no DGS10 value later than {cache_last:%Y-%m-%d}; keeping the existing "
                      f"cache {FRED_CACHE.name}")
                data = cached
            else:
                FRED_CACHE.parent.mkdir(parents=True, exist_ok=True)
                fetched.to_csv(FRED_CACHE)
                data = fetched

    rows = []
    # Fed target range now (percent, FRED units). Exact match.
    lower, upper = _latest(data["DFEDTARL"]), _latest(data["DFEDTARU"])
    rows.append(_row("Fed target range", "lower bound now, % (DFEDTARL)", 3.75, lower, _within(lower, 3.75, 0.0)))
    rows.append(_row("Fed target range", "upper bound now, % (DFEDTARU)", 4.00, upper, _within(upper, 4.00, 0.0)))

    # Sep 2026 hike: the first change of the upper bound in September 2026, in bp.
    upper_changes = data["DFEDTARU"].dropna().diff()
    sep = upper_changes[(upper_changes.index >= "2026-09-01") & (upper_changes.index <= "2026-09-30")]
    sep = sep[sep.abs() > 1e-9]
    if len(sep):
        hike_date, hike_bp = sep.index[0], sep.iloc[0] * 100
        our_hike = f"{hike_date:%Y-%m-%d}, {hike_bp:+.0f} bp"
        hike_match = bool(round(hike_bp) == 25)
    else:
        our_hike, hike_match = "none", False
    rows.append(_row("Sep 2026 hike", "change in upper bound, decision 2026-09-16, +25 bp", "+25 bp (from 2026-09-17)",
                     our_hike, hike_match))

    # CPI 2026-11-10: the day's change in DGS5 and DGS10, in bp.
    changes5, changes10 = _bp_changes(data, "DGS5"), _bp_changes(data, "DGS10")
    cpi_date = "2026-11-10"
    cpi5 = float(changes5.get(pd.Timestamp(cpi_date), np.nan))
    cpi10 = float(changes10.get(pd.Timestamp(cpi_date), np.nan))
    rows.append(_row("CPI 2026-11-10", "dDGS5, bp", 14, cpi5, _within(cpi5, 14, BP_TOL)))
    rows.append(_row("CPI 2026-11-10", "dDGS10, bp", 10, cpi10, _within(cpi10, 10, BP_TOL)))

    # Jobs (+5/+2) and GDP (-7/-7): the release date is not known, so list the candidate days whose
    # rounded bp changes match the reported pair, between 2026-10-01 and 2026-12-04.
    both = pd.DataFrame({"d5": changes5, "d10": changes10}).dropna()
    window = both[(both.index >= "2026-10-01") & (both.index <= "2026-12-04")]
    for label, pair in (("Jobs report (October)", (5, 2)), ("Q3 GDP", (-7, -7))):
        hits = window[(window["d5"].round() == pair[0]) & (window["d10"].round() == pair[1])]
        candidates = [f"{d:%Y-%m-%d}" for d in hits.index]
        rows.append(_row(label, f"candidate dates with dDGS5 {pair[0]:+d} / dDGS10 {pair[1]:+d} bp",
                         f"{pair[0]:+d} / {pair[1]:+d} bp", ", ".join(candidates) or "none", len(candidates) > 0))

    # VIX: levels on three dates and the % change on 2026-11-05.
    vix = data["VIXCLS"]
    for date, team in (("2026-11-05", 28.18), ("2026-11-20", 35.89), ("2026-12-03", 18.46)):
        ours = _value_on(vix, date)
        rows.append(_row("VIX", f"VIXCLS on {date}", team, ours, _within(ours, team, VIX_TOL)))
    pct = _pct_change_on(vix, "2026-11-05")
    rows.append(_row("VIX", "VIXCLS % change on 2026-11-05 (team: ~70%)", 0.70, pct,
                     _within(pct, 0.70, VIX_PCT_TOL)))

    # IG OAS (percent): 2026 low and three dates.
    oas = data["BAMLC0A0CM"].dropna()
    low = float(oas.min()) if len(oas) else np.nan
    rows.append(_row("IG OAS", "BAMLC0A0CM 2026 low, %", 0.73, low, _within(low, 0.73, PCT_TOL)))
    for date, team in (("2026-11-25", 0.99), ("2026-11-26", 0.99), ("2026-12-03", 0.93)):
        ours = _value_on(data["BAMLC0A0CM"], date)
        rows.append(_row("IG OAS", f"BAMLC0A0CM on {date}, %", team, ours, _within(ours, team, PCT_TOL)))

    return pd.DataFrame(rows)


def default_check() -> pd.DataFrame:
    """Compare the implied 5-year default probability with the team's 8.0% and the S&P reference rates.

    Returns:
        One row per check with columns finding, item, team_value, our_value, match. The S&P reference
        rows have match None (printed only).
    """
    ours = implied_default_probability(0.01, 0.4, 5.0)
    rows = [
        _row("Default probability", "5Y, 40% recovery, 100 bp spread", TEAM_DEFAULT_PROB, ours,
             _within(ours, TEAM_DEFAULT_PROB, 0.001)),
        _row("S&P reference", "BBB 5Y default, 1981-2024", SP_BBB_5Y_DEFAULT, np.nan, None),
        _row("S&P reference", "spec grade 5Y default, 1981-2024", SP_SPEC_GRADE_5Y_DEFAULT, np.nan, None),
    ]
    return pd.DataFrame(rows)


def main() -> None:
    """Run the three backtest periods and the checks, then save the CSVs and charts to OUTPUT_DIR.

    A FRED failure prints a warning and the backtest still finishes.
    """
    if PLACEHOLDER:
        print("team numbers file not found: using made-up anchors, no team comparison")
    market = load_market_data(DATA_START, DATA_END, SPREAD_SERIES, treasury_series=FUTURES.treasury_series,
                              futures_ticker=FUTURES.ticker, curve_series=CURVE_SERIES)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Each period gets its own proxy: BAA10Y shifted so it equals the team's anchor spread on the anchor date.
    results = {"proxy": {}}
    for name, (start, end, anchor, anchor_spread) in PERIODS.items():
        spread = anchored_spread(market[SPREAD_SERIES], anchor, anchor_spread, PROXY_COLUMN)
        results["proxy"][name] = run_period(market, BOND, spread, start, end, CONFIG, "proxy")

    anchors = {name: period[2] for name, period in PERIODS.items()}
    comparison = backtest_table(results, REPORTED, anchors)
    comparison.to_csv(OUTPUT_DIR / "backtest_comparison.csv")  # written before the charts
    print("\nBacktest: ours vs team")
    print(comparison.T.round(4))

    for name, out in results["proxy"].items():
        slug = name.lower().replace(" ", "_").replace("-", "_")  # "Jan-Jun 2020" -> "jan_jun_2020"
        period_dir = OUTPUT_DIR / slug
        period_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(period_dir / "sim_results.csv")
        summarize(out, f"{BOND.name}, {name}", period_dir, show=False)

    try:
        checks = fred_checks()
        checks.to_csv(OUTPUT_DIR / "fred_checks.csv", index=False)
        print("\nFRED checks")
        print(checks.to_string())
    except (FredError, KeyError, OSError, ValueError) as exc:  # OSError covers requests errors; KeyError a missing FRED column
        print(f"\nWarning: FRED checks skipped: {exc}")

    defaults = default_check()
    defaults.to_csv(OUTPUT_DIR / "default_check.csv", index=False)
    print("\nDefault probability check")
    print(defaults.to_string())


if __name__ == "__main__":
    main()
