"""Period backtests of one bond under any spread source, and the comparison tables built from them.

A spread source is a daily series of a bond's credit spread over the Treasury curve. The proxy
(BAA10Y shifted to an anchor level) and the Bloomberg spread are two sources. run_period() runs
the hedge on one period, backtest_table() compares a set of runs with the team's reported numbers,
and compare_sources() compares two sources period by period.
"""

import json
import math
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from bonds.bond import Bond

from .engine import HedgeConfig, HedgeSimulation
from .portfolio import Position, SimPortfolio
from .report import hedge_effectiveness

METRICS = ("unhedged_return", "hedged_return", "variance_cut", "futures_offset", "yield_variance_removed")
EXTRA_METRICS = ("carry", "yield_effect", "spread_effect", "futures_pnl", "cost", "contracts_at_start")

# Made-up periods and anchors, used only when the team numbers file is missing. The dates are the
# period windows; the anchor spread is a made-up 1.00% for every period, not the team's spread.
PLACEHOLDER_PERIODS = {
    "2022": ("2022-01-03", "2022-12-30", "2022-01-03", 0.0100),
    "Jan-Jun 2020": ("2020-01-02", "2020-06-30", "2020-02-21", 0.0100),
    "March 2020": ("2020-03-02", "2020-03-31", "2020-02-21", 0.0100),
}
_PERIOD_KEYS = ("start", "end", "anchor_date", "anchor_spread")


def anchored_spread(series: pd.Series, anchor_date: str, anchor_spread: float, name: str) -> pd.Series:
    """Shift a spread series so it equals `anchor_spread` on `anchor_date`.

    The daily changes are the series' own. Only the level moves, by a constant.

    Args:
        series: The spread series as decimals, on a DatetimeIndex.
        anchor_date: The date where the result equals `anchor_spread`, such as "2022-01-03".
        anchor_spread: The bond's reported spread on the anchor date, as a decimal.
        name: The name of the returned series, which becomes the market column name.

    Returns:
        The shifted spread as a decimal, named `name`, on the series' index.

    Raises:
        ValueError: If the anchor date is before the first row of `series`, or the series has
            no value on or before the anchor date.
    """
    anchor = pd.Timestamp(anchor_date)
    if anchor < series.index[0]:
        raise ValueError(f"anchor {anchor_date} is before the market data starts on {series.index[0]:%Y-%m-%d}")
    base = series.asof(anchor)  # last value on or before the anchor
    if pd.isna(base):
        raise ValueError(f"no {name} value on or before the anchor {anchor_date}")
    return (series - base + anchor_spread).rename(name)


def _spread_on(data: pd.DataFrame, name: str, day: pd.Timestamp, which: str, label: str, source: str) -> float:
    """Return the spread on an exact date of the filtered data, or NaN if that date has no row.

    A nearest-earlier value is not used: if the date was dropped, its spread is reported as NaN.

    Args:
        data: The filtered market data for the run.
        name: The spread column.
        day: The date to read.
        which: "start" or "end", used in the notice.
        label: The date as written, used in the notice.
        source: The spread source label, used in the notice.

    Returns:
        The spread as a decimal, or NaN if `day` is not in the filtered data index.
    """
    if day in data.index:
        return float(data.at[day, name])
    print(f"{source}: the period {which} {label} has no spread row, so spread_{which} is NaN")
    return float("nan")


def run_period(market: pd.DataFrame, bond: Bond, spread: pd.Series, start: str, end: str,
               config: HedgeConfig, source: str) -> pd.DataFrame:
    """Run the hedged backtest of one bond over one period, with the given spread series.

    The engine sizes the futures DV01 on all rows up to the period end, so the hedge is on from
    the first day of the period. Days inside [start, end] with no spread are dropped (never
    forward-filled). Rows before `start` are kept even when the spread is missing there, because
    they only feed the futures DV01 regression.

    Dropping days changes the engine's row-based logic: the 60-row futures DV01 window counts rows,
    `rebalance_every` counts rows, and a one-day P&L spans the gap left by a dropped day. So a run
    with gaps is not exactly comparable to one without. Check the printed drop count before
    comparing runs. `spread_start` and `spread_end` are NaN when that exact date was dropped (no
    nearest-earlier value is used).

    Args:
        market: Market data from load_market_data() covering the whole backtest window.
        bond: The bond to hedge.
        spread: The bond's daily spread as decimals, indexed by date. Its `name` is the column the
            spread becomes in the market data, so it must be set and must not clash with a column.
        start: First day of the period, "YYYY-MM-DD".
        end: Last day of the period, "YYYY-MM-DD".
        config: Hedge settings, such as HedgeConfig(ZN, 21, 9.0, curve_series=DEFAULT_CURVE).
        source: A label for the spread source, such as "proxy" or "bloomberg". It is stored in
            `out.attrs["spread_source"]` and printed when days are dropped.

    Returns:
        The results of HedgeSimulation.run(start=start). `out.attrs` also holds `spread_start`
        and `spread_end` (the spread on the start and end dates, as decimals) and `spread_source`.

    Raises:
        ValueError: If the spread has no name, its name is already a market column, or the
            simulation has no data on or after `start`.
    """
    name = spread.name
    if name is None:
        raise ValueError("the spread series needs a name, which becomes its market column")
    if name in market.columns:
        raise ValueError(f"spread name {name!r} clashes with an existing market column")
    data = market.copy()
    data.attrs = dict(market.attrs)
    data[name] = spread.reindex(market.index)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    in_period = (data.index >= start_ts) & (data.index <= end_ts)
    missing = in_period & data[name].isna().to_numpy()
    n_missing = int(missing.sum())
    if n_missing:
        print(f"{source}: {n_missing} day(s) in {start} to {end} have no spread and are dropped "
              f"(not forward-filled)")
    data = data.loc[~missing]
    data.attrs = dict(market.attrs)  # keep the contract and curve recorded by load_market_data()
    data = data.loc[:end]  # rows after the period are not needed
    portfolio = SimPortfolio([Position(bond, name)])
    out = HedgeSimulation(portfolio, data, config).run(start=start)
    out.attrs["spread_start"] = _spread_on(data, name, start_ts, "start", start, source)
    out.attrs["spread_end"] = _spread_on(data, name, end_ts, "end", end, source)
    out.attrs["spread_source"] = source
    return out


def load_team_numbers(path: str | Path) -> tuple[dict[str, tuple[str, str, str, float]],
                                                 dict[str, dict[str, float]], bool]:
    """Load the periods, anchors and the team's reported numbers from a JSON file.

    The file holds the team's numbers, so it is never committed. Its schema is
    `{"description": str, "periods": {name: {"start", "end", "anchor_date", "anchor_spread"}},
    "reported": {name: {metric: float}}}`, with dates as "yyyy-mm-dd" and the anchor spread as a
    decimal. If the file is missing, the made-up PLACEHOLDER_PERIODS are returned instead, with
    no reported numbers, and the caller is told so through `is_placeholder`.

    Args:
        path: The JSON file, such as data/processed/finance_team_bloomberg_anchors.json.

    Returns:
        A tuple (periods, reported, is_placeholder). `periods` maps each period name to
        (start, end, anchor_date, anchor_spread) as in the old PERIODS constant. `reported`
        maps each period name to {metric: value as a decimal}. `is_placeholder` is True when
        the file is missing.

    Raises:
        ValueError: If the file is not valid JSON, or a key, date or number is missing or wrong.
            Dates must be strict "yyyy-mm-dd" strings, and a period's start must be on or before its end.
            The message names the file, the period and the field.
    """
    path = Path(path)
    if not path.exists():
        return dict(PLACEHOLDER_PERIODS), {}, True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"{path} is not valid JSON: {err}") from err
    if not isinstance(data, dict) or not isinstance(data.get("description"), str) \
            or not isinstance(data.get("periods"), dict) or not isinstance(data.get("reported"), dict):
        raise ValueError(f"{path} needs a 'description' string, a 'periods' object and a 'reported' object")

    periods: dict[str, tuple[str, str, str, float]] = {}
    for name, spec in data["periods"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: period {name!r} must be an object")
        missing = [key for key in _PERIOD_KEYS if key not in spec]
        if missing:
            raise ValueError(f"{path}: period {name!r} is missing {missing}")
        dates = {key: _parse_date(spec[key], f"{path}: period {name!r} {key}")
                 for key in ("start", "end", "anchor_date")}
        if dates["start"] > dates["end"]:
            raise ValueError(f"{path}: period {name!r} starts {spec['start']} after it ends {spec['end']}")
        periods[name] = (spec["start"], spec["end"], spec["anchor_date"],
                         _finite_number(spec["anchor_spread"], f"{path}: period {name!r} anchor_spread"))

    reported: dict[str, dict[str, float]] = {}
    for name, metrics in data["reported"].items():
        if not isinstance(metrics, dict):
            raise ValueError(f"{path}: reported {name!r} must be an object of metric: number")
        reported[name] = {metric: _finite_number(value, f"{path}: reported {name!r} {metric}")
                          for metric, value in metrics.items()}
    return periods, reported, False


def _parse_date(value: object, where: str) -> date:
    """Return a "yyyy-mm-dd" string as a date, or raise ValueError naming the field.

    The format is strict: "2020", "None", null and a non-string are all rejected.

    Args:
        value: The JSON value, which must be a string.
        where: A description for the error message, such as the file, period and field.

    Returns:
        The date.

    Raises:
        ValueError: If the value is not a string holding a real yyyy-mm-dd date.
    """
    if not isinstance(value, str):
        raise ValueError(f"{where} must be a yyyy-mm-dd string, got {value!r}")
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as err:
        raise ValueError(f"{where} must be a valid yyyy-mm-dd date, got {value!r}") from err


def _finite_number(value: object, where: str) -> float:
    """Return `value` as a float, or raise ValueError if it is not a finite number (bools are rejected).

    Args:
        value: The JSON value to check.
        where: A description for the error message, such as the file and key.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not a finite int or float.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number, got {value!r}")
    return float(value)


def backtest_table(results: dict[str, dict[str, pd.DataFrame]], reported: dict[str, dict[str, float]],
                   anchors: dict[str, str | None] | None = None) -> pd.DataFrame:
    """Compare backtest runs with the team's reported numbers, one row per source and period.

    A period with no reported numbers gets no `_team` values (NaN). Metric names are checked
    against the keys of hedge_effectiveness().

    Args:
        results: Spread source -> period -> results from run_period().
        reported: Period -> metric -> the team's reported value, as decimals. Only the metrics
            listed for a period get `_ours` and `_team` columns for that period.
        anchors: Period -> anchor date of the proxy spread. Used for the "proxy" source only;
            other sources get None. Defaults to no anchors.

    Returns:
        A DataFrame indexed by "period" with one row per (source, period). Columns: `spread_source`,
        `anchor_date`, then `<metric>_ours` and `<metric>_team` for each reported metric, then the
        EXTRA_METRICS from hedge_effectiveness(), then `spread_start_bp` and `spread_end_bp`.

    Raises:
        ValueError: If `reported` names a metric that hedge_effectiveness() does not return.
    """
    anchors = {} if anchors is None else anchors
    rows = []
    for source, periods in results.items():
        for period, out in periods.items():
            eff = hedge_effectiveness(out)
            period_reported = reported.get(period, {})
            unknown = [metric for metric in period_reported if metric not in eff.index]
            if unknown:
                raise ValueError(f"unknown metric {unknown[0]!r} for period {period!r}; "
                                 f"use one of {list(eff.index)}")
            row = {
                "period": period,
                "spread_source": source,
                "anchor_date": anchors.get(period) if source == "proxy" else None,
            }
            for metric, team_value in period_reported.items():
                row[f"{metric}_ours"] = eff[metric]
                row[f"{metric}_team"] = team_value
            for metric in EXTRA_METRICS:
                row[metric] = eff[metric]
            row["spread_start_bp"] = out.attrs["spread_start"] * 10_000
            row["spread_end_bp"] = out.attrs["spread_end"] * 10_000
            rows.append(row)
    return pd.DataFrame(rows).set_index("period")


def compare_sources(proxy: dict[str, pd.DataFrame], bloomberg: dict[str, pd.DataFrame],
                    reported: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Compare two spread sources period by period, for every metric in METRICS.

    Only periods present in both sources are compared. "Changes most" is judged by the change in
    `hedged_return` (Bloomberg minus proxy): the period with the largest absolute change is True,
    and ties go to the first such period. All other rows are False.

    Args:
        proxy: Period -> results from run_period() with the proxy spread.
        bloomberg: Period -> results from run_period() with the Bloomberg spread.
        reported: Period -> metric -> the team's reported value, as decimals. A metric the team did
            not report is NaN in its `_team` column.

    Returns:
        A DataFrame indexed by "period". For each metric m in METRICS there are `m_proxy`,
        `m_bloomberg`, `m_team` and `m_change` (= bloomberg - proxy) columns. The last column,
        `changes_most`, is a bool.
    """
    periods = [p for p in proxy if p in bloomberg]
    rows = []
    for period in periods:
        eff_proxy = hedge_effectiveness(proxy[period])
        eff_bbg = hedge_effectiveness(bloomberg[period])
        row = {"period": period}
        for metric in METRICS:
            row[f"{metric}_proxy"] = eff_proxy[metric]
            row[f"{metric}_bloomberg"] = eff_bbg[metric]
            row[f"{metric}_team"] = reported.get(period, {}).get(metric, np.nan)
            row[f"{metric}_change"] = eff_bbg[metric] - eff_proxy[metric]
        rows.append(row)
    table = pd.DataFrame(rows, columns=["period"] + [c for m in METRICS for c in
                                                     (f"{m}_proxy", f"{m}_bloomberg", f"{m}_team", f"{m}_change")])
    table = table.set_index("period")
    table["changes_most"] = False
    changes = table["hedged_return_change"].abs()
    if changes.notna().any():
        table.loc[changes.idxmax(), "changes_most"] = True  # idxmax takes the first of ties
    return table
