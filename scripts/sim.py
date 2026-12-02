"""Hedge a corporate bond with 10-year Treasury futures and compare hedged and unhedged P&L.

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
from bonds.valuation import sharpe_ratio
from fred.fred_api import clean_dataset, get_dataset

BOND = Bond("Example Corp", 0.045, "2032-06-15", face=1_000_000)
SPREAD_SERIES = "BAMLC0A3CA"  # FRED option-adjusted spread index for the bond's rating

START, END = "2023-11-24", "2025-12-31"
REBALANCE_EVERY = 21
COST_PER_CONTRACT = 2.50
ZN_POINT_VALUE = 1_000
MAX_FFILL_DAYS = 3  # longest holiday gap to forward-fill
ROLL_OFFSET = 6  # the ZN roll is this many trading days before the last trading day of Mar, Jun, Sep, Dec

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / Path(__file__).stem
CACHE_DIR = ROOT / "data" / "raw"


def load_market_data(start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Return the market data the simulation needs, one row per trading day.

    The downloaded data is cached in `data/raw/`, so later runs do not call FRED
    or Yahoo. rf is the 3-month Treasury bill yield, used as the risk-free rate.

    FRED follows US federal holidays and CME follows its own, so some days are
    missing from one source. Days the futures did not trade are dropped. For the
    rest, forward-filling is fine: every gap is 1 or 2 days, the market that is
    open still moves the P&L, and the closed market's value simply stays at its
    last value. Gaps longer than MAX_FFILL_DAYS are left empty and those days
    are dropped.

    Args:
        start: First date, "YYYY-MM-DD".
        end: Last date, "YYYY-MM-DD".
        refresh: Download again even if a cached file exists.

    Returns:
        A DataFrame indexed by date with columns tsy10, oas, rf (decimals) and
        zn (futures price).
    """
    cache = CACHE_DIR / f"sim_market_data_{start}_{end}.csv"
    if cache.exists() and not refresh:
        raw = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        fred = get_dataset({"tsy10": "DGS10", "oas": SPREAD_SERIES, "rf": "DGS3MO"}, start, end) / 100
        yahoo_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # Yahoo's end date is exclusive
        zn = yf.download("ZN=F", start=start, end=yahoo_end, auto_adjust=False, progress=False)["Close"].squeeze()
        zn.index = pd.to_datetime(zn.index).tz_localize(None)
        raw = pd.concat([fred, zn.rename("zn")], axis=1)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache)

    raw = raw[raw["zn"].notna()]  # keep the days the futures traded; find_roll_dates counts them
    df = clean_dataset(raw, fill_limit=MAX_FFILL_DAYS)
    print(f"{len(df)} trading days, {int(raw.isna().any(axis=1).sum())} with a holiday gap filled forward")
    return df


def find_roll_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the days the ZN=F continuous series switches to the next contract.

    ZN=F follows the front-month contract, so its price jumps by the gap between
    two contracts when it rolls. The jump is not a gain or loss for a hedge that
    rolls its own position. The front month expires 7 business days before the
    last business day of Mar, Jun, Sep and Dec, and the series switches on the
    next trading day.

    Args:
        index: The trading days of the data.

    Returns:
        The roll days, one per complete quarter-end month in `index`.
    """
    rolls = []
    for (_, month), days in index.to_series().groupby([index.year, index.month]):
        if month % 3 != 0 or days.iloc[-1] + pd.Timedelta(days=4) < days.iloc[-1] + pd.offsets.MonthEnd(0):
            continue
        if len(days) > ROLL_OFFSET:
            rolls.append(days.iloc[-1 - ROLL_OFFSET])
    return pd.DatetimeIndex(rolls)


def futures_dv01(df: pd.DataFrame, window: int = 60) -> pd.Series:
    """Estimate the $ loss per ZN contract when the 10y yield rises 1bp.

    Roll days are left out of the regression: on those days the ZN=F change is
    the gap between two contracts, not a response to the yield move.

    Args:
        df: Market data from load_market_data().
        window: Rolling window in days for the regression.

    Returns:
        A Series indexed by date. Days before the first full window use the
        first full-window value. A window where the yield did not move, or
        where the estimate is not positive, keeps the last good value.

    Raises:
        ValueError: If no window gives a usable estimate, for example when
            `df` has fewer than `window` days.
    """
    rolls = df.index.isin(find_roll_dates(df.index))
    d_price = (df["zn"].diff() * ZN_POINT_VALUE).mask(rolls)
    d_bp = (df["tsy10"].diff() * 10_000).mask(rolls)  # same days in both, so cov and var use one sample
    min_days = window - (window // 63 + 1)  # rolls are about 63 trading days apart, so allow that many gaps
    var = d_bp.rolling(window, min_periods=min_days).var()
    beta = d_price.rolling(window, min_periods=min_days).cov(d_bp) / var.where(var > 0)  # flat yields: no estimate
    dv01 = (-beta).where(-beta > 0)  # a futures price that rises with yields is noise, not a hedge ratio
    if dv01.isna().all():
        raise ValueError(f"no {window}-day window with moving yields to estimate the futures DV01 "
                         f"({len(df)} days of data)")
    return dv01.ffill().bfill()


def contracts_to_short(bond_dv01: float, fut_dv01: float) -> int:
    """Return the number of ZN contracts to short (a positive whole number).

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
    implies, because the raw change is the gap between two contracts.

    Args:
        df: Market data from load_market_data().

    Returns:
        A DataFrame indexed by date with the bond value, DV01, futures position,
        the daily P&L pieces and the cumulative `unhedged` and `hedged` P&L.
        `hedged` is the sum of the four columns `hedged_carry`, `hedged_rate`,
        `hedged_spread` and `hedged_cost`.
    """
    fut_dv01 = futures_dv01(df)
    rolls = find_roll_dates(df.index)
    short = 0
    rows = []
    prev = None

    for i, (date, r) in enumerate(df.iterrows()):
        y = r.tsy10 + r.oas  # yield = Treasury + spread
        value = BOND.value(y, date)  # $ value of the position
        b_dv01 = BOND.dv01(y, date)  # $ per 1bp

        bond_pnl = time_pnl = rate_pnl = spread_pnl = carry = fut_pnl = cost = 0.0
        if prev is not None:
            value_old_yield = BOND.value(prev["yield"], date)
            value_new_rate = BOND.value(r.tsy10 + prev["oas"], date)
            time_pnl = value_old_yield - prev["value"]
            rate_pnl = value_new_rate - value_old_yield
            spread_pnl = value - value_new_rate
            bond_pnl = value - prev["value"]
            # coupons paid since the previous day; value() is the dirty price, which drops by the coupon
            # on the payment date, so booking the cash that day (not a daily accrual) offsets the drop
            prev_flows = BOND.cash_flows(prev["date"])
            carry = float(prev_flows.loc[prev_flows["t"] <= years_between(prev["date"], date) + 1e-9, "cash_flow"].sum())

            d_zn = r.zn - prev["zn"]
            if date in rolls:  # the raw change is the gap between two contracts, so use the yield-implied change
                d_zn = -fut_dv01.loc[date] / ZN_POINT_VALUE * (r.tsy10 - prev["tsy10"]) * 10_000
            fut_pnl = -short * d_zn * ZN_POINT_VALUE

        if i % REBALANCE_EVERY == 0:
            new_short = contracts_to_short(b_dv01, fut_dv01.loc[date])
            cost = abs(new_short - short) * COST_PER_CONTRACT
            short = new_short

        rows.append(dict(date=date, value=value, zn=r.zn, rf=r.rf, yield_=y, bond_dv01=b_dv01,
                         contracts_short=short, roll=date in rolls, bond_pnl=bond_pnl, time_pnl=time_pnl,
                         rate_pnl=rate_pnl, spread_pnl=spread_pnl, carry=carry, fut_pnl=fut_pnl, cost=cost))
        prev = {"date": date, "value": value, "zn": r.zn, "tsy10": r.tsy10, "oas": r.oas, "yield": y}

    out = pd.DataFrame(rows).set_index("date")
    out["unhedged"] = (out.bond_pnl + out.carry).cumsum()
    out["hedged"] = (out.bond_pnl + out.carry + out.fut_pnl - out.cost).cumsum()
    out["hedged_carry"] = (out.carry + out.time_pnl).cumsum()
    out["hedged_rate"] = (out.rate_pnl + out.fut_pnl).cumsum()
    out["hedged_spread"] = out.spread_pnl.cumsum()
    out["hedged_cost"] = (-out.cost).cumsum()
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
    print("\nZN roll days:", ", ".join(d.strftime("%Y-%m-%d") for d in out.index[out.roll]))

    out[["unhedged", "hedged"]].plot(title=f"{BOND.name}: cumulative P&L, {START} to {END}")
    plt.ylabel("$")
    plt.axhline(0, color="grey", lw=0.8)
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
