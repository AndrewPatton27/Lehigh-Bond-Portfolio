"""Re-run the Finance team's AT&T 4.35% 2029 ZN backtest with AT&T's real Bloomberg bond data.

This is the Bloomberg version of scripts/sims/finance_findings.py. That script prices the bond off a
proxy: BAA10Y moved to match AT&T's reported spread on an anchor date. When the Bloomberg CSV exists,
this script prices the bond off AT&T's own Bloomberg YTM instead (spread = YTM minus the Treasury curve at
remaining maturity), checks the model's clean price against PX_LAST, and compares the engine spread with
the Z-spread and the 5Y CDS (comparison only; they never enter the engine). It always runs the proxy too
and compares the two sources. The logic lives in `src/sim` (`sim.backtest` and
`sim.bloomberg`). This script only sets the bond and the settings, then calls the package.

The Bloomberg CSV is licensed data. It is NOT in the repo and must never be committed or pushed,
and neither may anything this script writes from it (the CSVs and PNGs in OUTPUT_DIR). To get the
data and its format, see docs/bloomberg_data.md. Without the CSV the script falls back to the proxy
spread and prints one line saying so.

Outputs in `outputs/sims/finance_findings_bloomberg/`:
- `backtest_comparison.csv`: our backtest with the team's reported numbers, one row per (source, period).
- `proxy_vs_bloomberg.csv`: each metric from the proxy and the Bloomberg spread, the team's value and the change.
- `price_check.csv`: model clean price against Bloomberg PX_LAST, per period.
- `credit_compare.csv`: the engine spread, Bloomberg Z-spread, CDS 5Y and their basis, by date.
- One folder per period (`sim_results.csv`, `pnl.png`, `pnl_breakdown.png`), holding the results of the source used (Bloomberg if the CSV was found, otherwise the proxy).

The FRED and default-probability checks are NOT repeated here. Run scripts/sims/finance_findings.py for those.

Run from anywhere with `python scripts/sims/finance_findings_bloomberg.py`.
"""

from pathlib import Path

import pandas as pd

from bonds.bond import Bond
from sim import DEFAULT_CURVE, ZN, HedgeConfig, load_market_data, summarize
from sim.backtest import anchored_spread, backtest_table, compare_sources, load_team_numbers, run_period
from sim.bloomberg import (align_to_market, credit_compare, curve_spread, load_bond_data, price_check,
                           resolve_spread_source)

# ---- settings: edit these ----------------------------------------------------------------------------
BOND = Bond("AT&T", 0.0435, "2029-03-01", face=10_000_000, cusip="00206RHJ4", rating="BBB")
FUTURES = ZN  # 10-year Treasury future, the one the team hedged with
REBALANCE_EVERY = 21  # trading days between hedge rebalances
COST_PER_CONTRACT = 9.0  # $ per contract traded, each side
CURVE_SERIES = DEFAULT_CURVE  # prices the bond at its remaining maturity off the Treasury curve
# Proxy: the team used AT&T's own Bloomberg yield. We have no bond-level prices, so the bond's spread is
# BAA10Y moved up or down so it equals AT&T's reported spread on an anchor date. The anchor only sets the
# level (no path look-ahead). BAA10Y = Baa - 10Y, and the bond is priced near 7 years, so 7s10s slope
# moves leak into the proxy's spread P&L. The same caveat applies to finance_findings.py.
SPREAD_SERIES = "BAA10Y"
# The periods, anchors and the team's reported numbers load from the same JSON file as finance_findings.py.
# Loaded, not copied here. Made-up placeholders are used if the file is missing.
ROOT = Path(__file__).resolve().parents[2]
TEAM_NUMBERS_FILE = ROOT / "data" / "processed" / "finance_team_bloomberg_anchors.json"
# Not imported from finance_findings.py: scripts/ is not a package, so this script calls the same loader itself.
# PERIODS: period name -> (start, end, anchor date, spread on the anchor date as a decimal).
# REPORTED: period name -> {metric: value as a decimal}. PLACEHOLDER: True if the file is missing.
PERIODS, REPORTED, PLACEHOLDER = load_team_numbers(TEAM_NUMBERS_FILE)
DATA_START, DATA_END = "2019-09-03", "2022-12-30"  # history before 2020 for the 60-day futures DV01 regression

SPREAD_SOURCE = "bloomberg"  # "bloomberg" or "proxy"
# Licensed Bloomberg data: never commit it, and never commit the outputs written from it.
BLOOMBERG_CSV = ROOT / "data" / "processed" / "att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv"
BLOOMBERG_PREFIX = "att"
PRICE_FLAG = 0.25  # price points per 100: flag a period whose model clean price misses PX_LAST by more
PROXY_COLUMN, BLOOMBERG_COLUMN = "ATT_PROXY", "ATT_BBG"

OUTPUT_DIR = ROOT / "outputs" / Path(__file__).parent.name / Path(__file__).stem
# ------------------------------------------------------------------------------------------------------


def config() -> HedgeConfig:
    """Build the hedge settings shared by both spread sources.

    Returns:
        A HedgeConfig with the futures, rebalance interval, cost and curve from the settings above.
    """
    return HedgeConfig(FUTURES, REBALANCE_EVERY, COST_PER_CONTRACT, curve_series=CURVE_SERIES)


def slugify(name: str) -> str:
    """Turn a period name into a folder name.

    Args:
        name: A key of PERIODS, such as "Jan-Jun 2020".

    Returns:
        The name in lower case with spaces and hyphens replaced by underscores, such as "jan_jun_2020".
    """
    return name.lower().replace(" ", "_").replace("-", "_")


def bloomberg_spread(market: pd.DataFrame, data: pd.DataFrame) -> pd.Series:
    """Build the Bloomberg spread the engine uses: the bond's YTM minus the Treasury curve at its maturity.

    Args:
        market: Market data from load_market_data() with the curve_<id> columns.
        data: Bloomberg rows from align_to_market(), with a `ytm` column.

    Returns:
        The spread as a decimal on the market's index, named BLOOMBERG_COLUMN. NaN on days without a
        Bloomberg row.
    """
    return curve_spread(market, data["ytm"], BOND.maturity, CURVE_SERIES, BLOOMBERG_COLUMN)


def run_proxy(market: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run each period with the proxy spread (BAA10Y anchored to AT&T's reported spread).

    Args:
        market: Full market data from load_market_data() for DATA_START to DATA_END.

    Returns:
        Period name -> results from run_period(), keys as in PERIODS.
    """
    results = {}
    for name, (start, end, anchor, anchor_spread) in PERIODS.items():
        spread = anchored_spread(market[SPREAD_SERIES], anchor, anchor_spread, PROXY_COLUMN)
        results[name] = run_period(market, BOND, spread, start, end, config(), "proxy")
    return results


def run_bloomberg(market: pd.DataFrame, spread: pd.Series) -> dict[str, pd.DataFrame]:
    """Run each period with the Bloomberg spread.

    Args:
        market: Full market data from load_market_data() for DATA_START to DATA_END.
        spread: The Bloomberg spread from bloomberg_spread(), named BLOOMBERG_COLUMN.

    Returns:
        Period name -> results from run_period(), keys as in PERIODS.
    """
    return {name: run_period(market, BOND, spread, start, end, config(), "bloomberg")
            for name, (start, end, _anchor, _level) in PERIODS.items()}


def write_bloomberg_checks(results: dict[str, pd.DataFrame], data: pd.DataFrame, spread: pd.Series) -> dict:
    """Run the price and credit checks on the Bloomberg data and save their CSVs.

    Args:
        results: Period name -> Bloomberg results from run_bloomberg().
        data: Bloomberg rows from align_to_market().
        spread: The Bloomberg spread from bloomberg_spread(), used for the credit comparison.

    Returns:
        A dict with the `price_check` and `credit_compare` DataFrames.
    """
    prices = price_check(results, data, BOND, PRICE_FLAG)
    prices.to_csv(OUTPUT_DIR / "price_check.csv")
    print("\nPrice check: model clean price vs Bloomberg PX_LAST (points per 100)")
    print(prices.round(4).to_string())

    credit = credit_compare(data, spread)
    credit.to_csv(OUTPUT_DIR / "credit_compare.csv")
    return {"price_check": prices, "credit_compare": credit}


def write_source_comparison(proxy: dict[str, pd.DataFrame], bloomberg: dict[str, pd.DataFrame]) -> None:
    """Compare the proxy and Bloomberg runs, save the table and print which period changes most.

    Args:
        proxy: Period name -> proxy results from run_proxy().
        bloomberg: Period name -> Bloomberg results from run_bloomberg().
    """
    comparison = compare_sources(proxy, bloomberg, REPORTED)
    comparison.to_csv(OUTPUT_DIR / "proxy_vs_bloomberg.csv")
    print("\nProxy vs Bloomberg")
    print(comparison.T.round(4).to_string())
    changed = comparison.index[comparison["changes_most"]]
    if len(changed):
        print(f"Hedged return changes most in: {changed[0]}")


def save_period_results(results: dict[str, pd.DataFrame], source: str) -> None:
    """Save each period's results and summary charts for one spread source.

    Args:
        results: Period name -> results for `source`.
        source: "proxy" or "bloomberg", used in the chart titles.
    """
    for name, out in results.items():
        period_dir = OUTPUT_DIR / slugify(name)
        period_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(period_dir / "sim_results.csv")
        summarize(out, f"{BOND.name}, {name} ({source} spread)", period_dir, show=False)


def main(source: str = SPREAD_SOURCE, path: Path = BLOOMBERG_CSV) -> None:
    """Run the backtest with the Bloomberg or proxy spread, compare the two and save the outputs.

    Args:
        source: "bloomberg" to use the Bloomberg CSV at `path`, or "proxy" to skip it.
        path: The Bloomberg CSV in the format described in docs/bloomberg_data.md.

    Raises:
        ValueError: If `source` is not "bloomberg" or "proxy", or the Bloomberg CSV fails its checks.
    """
    source = resolve_spread_source(source, path)
    if PLACEHOLDER:
        print("team numbers file not found: using made-up anchors, no team comparison")
    market = load_market_data(DATA_START, DATA_END, SPREAD_SERIES, treasury_series=FUTURES.treasury_series,
                              futures_ticker=FUTURES.ticker, curve_series=CURVE_SERIES)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {"proxy": run_proxy(market)}
    if source == "bloomberg":
        print("Notice: outputs use licensed Bloomberg data and must not be committed or pushed.")
        periods = {name: period[:2] for name, period in PERIODS.items()}
        data = align_to_market(load_bond_data(path, BLOOMBERG_PREFIX, periods), market, periods)
        spread = bloomberg_spread(market, data)  # computed once, shared by the run and the checks
        results["bloomberg"] = run_bloomberg(market, spread)
        write_bloomberg_checks(results["bloomberg"], data, spread)
        write_source_comparison(results["proxy"], results["bloomberg"])

    comparison = backtest_table(results, REPORTED, {name: period[2] for name, period in PERIODS.items()})
    comparison.to_csv(OUTPUT_DIR / "backtest_comparison.csv")  # written before the charts
    print("\nBacktest: ours vs team")
    print(comparison.T.round(4).to_string())

    save_period_results(results[source], source)


if __name__ == "__main__":
    main()
