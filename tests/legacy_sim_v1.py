# Frozen copy of scripts/sim.py before the src/sim refactor (2026-12-06), used only to check the package reproduces it.
"""Hedge a corporate bond with 5-year Treasury futures (ZF) and compare hedged and unhedged P&L.

Run from anywhere with `python scripts/sim.py`. Needs `FRED_API_KEY` in the repo root `.env`.
Market data is cached in `data/raw/`; delete the file (or pass refresh=True) to download it again.
Writes `pnl.png`, `pnl_breakdown.png` and `sim_results.csv` to `outputs/sim/`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

from bonds.bond import Bond
from bonds.tenor import years_between
from bonds.valuation import NUMBER_TYPES, sharpe_ratio
from fred.fred_api import clean_dataset, get_dataset

START, END = "2020-01-02", "2025-01-02"  # same window as scripts/1msimulation.py

# Same bond as scripts/1msimulation.py: 5% semiannual coupon, $100,000 face, 5 years to maturity from START
BOND = Bond("Example Corp", 0.05, pd.Timestamp(START) + pd.DateOffset(years=5), face=100_000)
# Moody's Baa yield minus the 10-year Treasury yield, as in scripts/1msimulation.py. FRED has its full history;
# the ICE BofA OAS series (e.g. BAMLC0A3CA) only keep 3 years since April 2026. Stored in the `oas` column.
SPREAD_SERIES = "BAA10Y"
TREASURY_SERIES = "DGS5"  # same inputs as scripts/1msimulation.py
FUTURES_TICKER = "ZF=F"
REBALANCE_EVERY = 21
COST_PER_CONTRACT = 2.50
FUTURES_POINT_VALUE = 1_000  # $ per point; ZF and ZN are both $1,000

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / Path(__file__).stem
CACHE_DIR = ROOT / "data" / "raw"


def load_market_data(start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Return the market data the simulation needs, one row per trading day.

    The downloaded data is cached in `data/raw/`, so later runs do not call FRED
    or Yahoo. rf is the 3-month Treasury bill yield, used as the risk-free rate.

    FRED follows US federal holidays and CME follows its own, so some days are
    missing from one source. Only the days present in both FRED and Yahoo are
    kept, as in scripts/1msimulation.py, so nothing is forward-filled.

    Args:
        start: First date, "YYYY-MM-DD".
        end: Last date, "YYYY-MM-DD".
        refresh: Download again even if a cached file exists.

    Returns:
        A DataFrame indexed by date with columns tsy, oas, rf (decimals) and
        fut (futures price).
    """
    ticker = FUTURES_TICKER.replace("=", "")  # "=" is not safe in file names
    cache = CACHE_DIR / f"sim_market_data_{TREASURY_SERIES}_{SPREAD_SERIES}_{ticker}_{start}_{end}.csv"
    if cache.exists() and not refresh:
        raw = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        fred = get_dataset({"tsy": TREASURY_SERIES, "oas": SPREAD_SERIES, "rf": "DGS3MO"}, start, end) / 100
        yahoo_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # Yahoo's end date is exclusive
        fut = yf.download(FUTURES_TICKER, start=start, end=yahoo_end, auto_adjust=False,
                          progress=False)["Close"].squeeze()
        fut.index = pd.to_datetime(fut.index).tz_localize(None)
        raw = pd.concat([fred, fut.rename("fut")], axis=1)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache)

    n_raw = len(raw)
    raw = raw.dropna(subset=["tsy", "oas", "rf", "fut"])  # days in both FRED and Yahoo, like 1msimulation's dropna()
    df = clean_dataset(raw)
    print(f"{len(df)} trading days in both FRED and Yahoo, {n_raw - len(df)} dropped")
    return df


def find_roll_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the days the ZF=F continuous series switches to the next contract.

    ZF=F follows the front-month contract, so its price jumps by the gap between
    two contracts when it rolls. The jump is not a gain or loss for a hedge that
    rolls its own position. ZF trades until the last business day of its
    contract month (Mar, Jun, Sep, Dec), and the series switches on the next
    trading day, the first one of Jan, Apr, Jul or Oct. Evidence (DGS5 vs ZF=F,
    2020-2025): on those days the futures change minus the change implied by the
    yield move (DV01 about $44) was the largest of the surrounding 17 trading
    days in 13 of 20 quarters (top 3 in 17), e.g. 2021-04-01 -$643, 2022-01-03 -$633,
    2022-10-03 -$806. The last day of the quarter-end month was ordinary.
    Weak quarters (2023-04, 2024-01) had small contract gaps.

    Args:
        index: The trading days of the data.

    Returns:
        The roll days: the first trading day of each Jan, Apr, Jul and Oct in
        `index`. The first day of `index` is skipped, since there is no
        previous close to jump from.
    """
    rolls = [days.iloc[0] for (_, month), days in index.to_series().groupby([index.year, index.month])
             if month % 3 == 1 and days.iloc[0] != index[0]]
    return pd.DatetimeIndex(rolls)


def futures_dv01(df: pd.DataFrame, window: int = 60) -> pd.Series:
    """Estimate the $ loss per futures contract when the 5y yield rises 1bp.

    Roll days are left out of the regression: on those days the ZF=F change is
    the gap between two contracts, not a response to the yield move.

    Args:
        df: Market data from load_market_data().
        window: Rolling window in days for the regression.

    Returns:
        A Series indexed by date. The first estimate is on row `window`, the
        first day with `window` daily changes, so earlier days are NaN (no
        look-ahead). A roll day counts as a day in the window but its change
        is left out, so a window with a roll needs one value fewer. A window
        where the yield did not move, or where the estimate is not positive,
        is NaN. There is no forward fill: run_sim does not rebalance on those days.

    Raises:
        ValueError: If no window gives a usable estimate, for example when
            `df` has fewer than `window` days.
    """
    rolls = df.index.isin(find_roll_dates(df.index))
    d_price = (df["fut"].diff() * FUTURES_POINT_VALUE).mask(rolls)
    d_bp = (df["tsy"].diff() * 10_000).mask(rolls)  # same days in both, so cov and var use one sample
    count = d_bp.rolling(window).count()  # changes in the window; the first day has none
    rolls_in_window = pd.Series(rolls, index=df.index).astype(int).rolling(window).sum()
    enough = count + rolls_in_window >= window  # a masked roll day counts as a full day
    var = d_bp.rolling(window, min_periods=1).var()
    beta = d_price.rolling(window, min_periods=1).cov(d_bp) / var.where(var > 0)  # flat yields: no estimate
    estimate = (-beta).where(enough)
    dv01 = estimate.where(estimate > 0)  # a futures price that rises with yields is noise, not a hedge ratio
    if dv01.isna().all():
        raise ValueError(f"no {window}-day window with moving yields to estimate the futures DV01 "
                         f"({len(df)} days of data)")
    return dv01


def contracts_to_short(bond_dv01: float, fut_dv01: float) -> int:
    """Return the number of futures contracts to short (a positive whole number).

    Args:
        bond_dv01: The bond's DV01 in $.
        fut_dv01: One contract's DV01 in $.

    Raises:
        ValueError: If `fut_dv01` is not a positive number.
    """
    if not fut_dv01 > 0 or fut_dv01 == float("inf"):  # also catches NaN
        raise ValueError(f"futures DV01 must be a positive number, got {fut_dv01!r}")
    return int(round(bond_dv01 / fut_dv01))


def run_sim(df: pd.DataFrame) -> pd.DataFrame:
    """Run the hedged and unhedged simulation day by day.

    Each day's change in the bond's value is split in three. `time_pnl` is the
    change from one day passing at the old yield. `rate_pnl` is the change from
    the Treasury yield moving, and `spread_pnl` is the change from the spread
    moving. `carry` is the coupon cash paid that day (0 on most days); the value
    is a dirty price, so its accrued interest is already in `time_pnl`. On roll
    days the futures price change is replaced by the change the yield move
    implies, because the raw change is the gap between two contracts. If that
    day has no DV01 estimate, the last one before it is used. No short is held
    until the first day with a futures DV01 estimate; the first rebalance is
    that day, then one every REBALANCE_EVERY days. A rebalance day with no
    estimate waits for the next day that has one. The short is closed on the
    maturity day and its cost is charged that day.

    Args:
        df: Market data from load_market_data().

    Returns:
        A DataFrame indexed by date with the bond value, DV01, futures position,
        the daily P&L pieces and the cumulative `unhedged` and `hedged` P&L.
        `hedged` is the sum of the four columns `hedged_carry`, `hedged_rate`,
        `hedged_spread` and `hedged_cost`. `portfolio_value` is the bond value
        plus coupon cash; `hedged_portfolio_value` is the starting value plus
        the hedged P&L.

    Raises:
        ValueError: If BOND.maturity is a number of years rather than a date.
            pd.Timestamp would turn it into a 1970 date, so every day would
            look matured.
    """
    if isinstance(BOND.maturity, NUMBER_TYPES):  # a number would become a 1970 timestamp
        raise ValueError(f"BOND.maturity must be a date, not {BOND.maturity} years")
    fut_dv01 = futures_dv01(df)
    last_fut_dv01 = fut_dv01.ffill()  # roll days with no estimate use the last one before them (no look-ahead)
    rolls = find_roll_dates(df.index)
    maturity = pd.Timestamp(BOND.maturity)
    short = 0
    last_rebalance = None  # row number of the last rebalance
    rows = []
    prev = None

    for i, (date, r) in enumerate(df.iterrows()):
        y = r.tsy + r.oas  # yield = Treasury + spread
        matured = date >= maturity  # the final payment is booked as carry, so the bond is worth 0 from then on
        value = 0.0 if matured else BOND.value(y, date)  # $ value of the position
        b_dv01 = 0.0 if matured else BOND.dv01(y, date)  # $ per 1bp

        bond_pnl = time_pnl = rate_pnl = spread_pnl = carry = fut_pnl = cost = 0.0
        if prev is not None:
            value_old_yield = 0.0 if matured else BOND.value(prev["yield"], date)
            value_new_rate = 0.0 if matured else BOND.value(r.tsy + prev["oas"], date)
            time_pnl = value_old_yield - prev["value"]
            rate_pnl = value_new_rate - value_old_yield
            spread_pnl = value - value_new_rate
            bond_pnl = value - prev["value"]
            # coupons paid since the previous day; value() is the dirty price, which drops by the coupon
            # on the payment date, so booking the cash that day (not a daily accrual) offsets the drop
            if prev["date"] < maturity:  # nothing is left to pay once the bond has matured
                prev_flows = BOND.cash_flows(prev["date"])
                carry = float(prev_flows.loc[prev_flows["t"] <= years_between(prev["date"], date) + 1e-9,
                                             "cash_flow"].sum())

            d_fut = r.fut - prev["fut"]
            if date in rolls and short != 0:  # no position, no P&L; the raw change is the gap between two contracts, so use the yield-implied change
                d_fut = -last_fut_dv01.loc[date] / FUTURES_POINT_VALUE * (r.tsy - prev["tsy"]) * 10_000
            fut_pnl = -short * d_fut * FUTURES_POINT_VALUE

        due = last_rebalance is None or i - last_rebalance >= REBALANCE_EVERY
        if due and pd.notna(fut_dv01.loc[date]):
            new_short = contracts_to_short(b_dv01, fut_dv01.loc[date])
            cost = abs(new_short - short) * COST_PER_CONTRACT
            short = new_short
            last_rebalance = i
        elif matured and short != 0:  # close the hedge on the maturity day, not at the next scheduled rebalance
            cost = abs(short) * COST_PER_CONTRACT
            short = 0

        rows.append(dict(date=date, value=value, fut=r.fut, rf=r.rf, yield_=y, bond_dv01=b_dv01,
                         contracts_short=short, roll=date in rolls, bond_pnl=bond_pnl, time_pnl=time_pnl,
                         rate_pnl=rate_pnl, spread_pnl=spread_pnl, carry=carry, fut_pnl=fut_pnl, cost=cost))
        prev = {"date": date, "value": value, "fut": r.fut, "tsy": r.tsy, "oas": r.oas, "yield": y}

    out = pd.DataFrame(rows).set_index("date")
    out["unhedged"] = (out.bond_pnl + out.carry).cumsum()
    out["hedged"] = (out.bond_pnl + out.carry + out.fut_pnl - out.cost).cumsum()
    out["hedged_carry"] = (out.carry + out.time_pnl).cumsum()
    out["hedged_rate"] = (out.rate_pnl + out.fut_pnl).cumsum()
    out["hedged_spread"] = out.spread_pnl.cumsum()
    out["hedged_cost"] = (-out.cost).cumsum()
    out["cash"] = out.carry.cumsum()  # coupons received, held as cash
    out["portfolio_value"] = out.value + out.cash  # unhedged: bond value + cash
    out["hedged_portfolio_value"] = out.value.iloc[0] + out.hedged  # bond + cash + futures P&L - costs
    return out


def pnl_sources(out: pd.DataFrame) -> pd.DataFrame:
    """Return the total P&L of each portfolio split by where it came from.

    Args:
        out: Results from run_sim().

    Returns:
        A DataFrame with one row per source (carry and time, rate moves, spread
        moves, costs, total) and columns `unhedged` and `hedged`. For the hedged
        column, the rate row is the bond's rate P&L plus the futures P&L.
    """
    last = out.iloc[-1]
    unhedged = {"carry and time": last.hedged_carry, "rate moves": out.rate_pnl.sum(),
                "spread moves": last.hedged_spread, "costs": 0.0}
    hedged = {"carry and time": last.hedged_carry, "rate moves": last.hedged_rate,
              "spread moves": last.hedged_spread, "costs": last.hedged_cost}
    table = pd.DataFrame({"unhedged": unhedged, "hedged": hedged})
    table.loc["total"] = table.sum()
    return table


def summarize(out: pd.DataFrame) -> None:
    """Print the P&L statistics and save the charts to OUTPUT_DIR.

    Args:
        out: Results from run_sim().
    """
    daily = out[["unhedged", "hedged"]].diff().dropna()
    stats = pd.DataFrame({
        "total P&L ($)": out[["unhedged", "hedged"]].iloc[-1],
        "daily P&L std ($)": daily.std(),
        "worst day ($)": daily.min(),
        "max drawdown ($)": (out[["unhedged", "hedged"]] - out[["unhedged", "hedged"]].cummax()).min(),
        "Sharpe ratio": pd.Series({c: sharpe_ratio(out, c) for c in ["unhedged", "hedged"]}),
    })
    print(stats.round({"total P&L ($)": 0, "daily P&L std ($)": 0, "worst day ($)": 0,
                       "max drawdown ($)": 0, "Sharpe ratio": 2}))
    print("\nTotal P&L by source ($)")
    print(pnl_sources(out).round(0))
    print("\nFutures roll days:", ", ".join(d.strftime("%Y-%m-%d") for d in out.index[out.roll]))

    initial_value = out.portfolio_value.iloc[0]
    print(f"\nStarting portfolio value: ${initial_value:,.2f}")
    print(f"Ending portfolio value, unhedged: ${out.portfolio_value.iloc[-1]:,.2f}")
    print(f"Ending portfolio value, hedged: ${out.hedged_portfolio_value.iloc[-1]:,.2f}")

    ax = out[["portfolio_value", "hedged_portfolio_value"]].rename(
        columns={"portfolio_value": "Bond value + cash", "hedged_portfolio_value": "Bond + cash + futures"}
    ).plot(title=f"{BOND.name}: portfolio value, {START} to {END}")
    ax.axhline(initial_value, color="grey", lw=0.8, linestyle="--", label="Initial value")
    ax.legend()
    plt.ylabel("Portfolio value ($)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pnl.png", dpi=150)

    out[["hedged_carry", "hedged_rate", "hedged_spread", "hedged_cost"]].plot(
        title=f"{BOND.name}: hedged P&L by source")
    plt.ylabel("$")
    plt.axhline(0, color="grey", lw=0.8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pnl_breakdown.png", dpi=150)
    plt.show()


def main() -> None:
    """Load the data, run the simulation, print the summary and save the results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_market_data(START, END)
    results = run_sim(data)
    summarize(results)
    results.to_csv(OUTPUT_DIR / "sim_results.csv")


if __name__ == "__main__":
    main()
