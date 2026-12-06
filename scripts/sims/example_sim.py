"""Hedge a made-up portfolio of corporate bonds with Treasury futures on synthetic market data.

This is a teaching example. Every market series here is made up: the yields, the spreads and the
futures price come from seeded random walks, so the data has no real market meaning. Nothing is
downloaded and no API key is needed. The run is reproducible: the same SEED gives the same numbers.

To try a different portfolio, edit BONDS in the settings block and run from anywhere:
    python scripts/sims/example_sim.py

Each bond is priced at the Treasury yield at its remaining maturity, read off a synthetic curve, plus
its rating's spread (SPREAD_BY_RATING). The hedge is a short in FUTURES, sized so its DV01 offsets the
portfolio's DV01. The script prints the P&L statistics of the hedged and unhedged portfolios and saves
`pnl.png`, `pnl_breakdown.png` and `sim_results.csv` to `outputs/sims/example_sim/`.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from bonds.bond import Bond
from sim import (
    CURVE_TENORS,
    DEFAULT_CURVE,
    DEFAULT_SPREAD_BY_RATING,
    ZF,
    # ZN,  # switch FUTURES below to ZN to hedge with the 10-year contract (needs the DGS10 curve point)
    HedgeConfig,
    HedgeSimulation,
    SimPortfolio,
    rating_key,
    summarize,
)
from sim.curve import check_curve, curve_columns
from sim.futures import FuturesContract

# ---- settings: edit these ----------------------------------------------------------------------------
START, END = "2020-01-02", "2024-12-31"
SEED = 7  # the synthetic market is reproducible: the same seed gives the same data

# Made-up bonds: issuer, coupon (decimal), maturity date, face ($), rating.
BONDS = [
    Bond("Alpha Corp", 0.03, "2023-06-15", face=2_000_000, rating="AAA"),  # matures inside the window
    Bond("Beta Corp", 0.045, "2028-03-01", face=3_000_000, rating="A"),
    Bond("Gamma Corp", 0.06, "2031-09-15", face=5_000_000, rating="BBB"),
]
# Rating -> spread series id. DEFAULT_SPREAD_BY_RATING is a placeholder mapping (see sim/portfolio.py).
SPREAD_BY_RATING = DEFAULT_SPREAD_BY_RATING
FUTURES = ZF  # switch to ZN for the 10-year contract
# Curve points the synthetic Treasury curve is built from. Each bond is priced off this curve at its
# remaining maturity, plus its spread (the spread is the same at every maturity).
CURVE_SERIES = DEFAULT_CURVE
REBALANCE_EVERY = 21  # trading days between hedge rebalances
COST_PER_CONTRACT = 2.50  # $ per contract traded

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / Path(__file__).parent.name / Path(__file__).stem

# ---- synthetic model: change with care, it sets how the made-up market behaves ----------------------
LEVEL_SD = 0.0005  # daily sd of the curve's level factor shocks (about 5 bp)
SLOPE_SD = 0.0002  # daily sd of the curve's slope factor shocks (about 2 bp)
FACTOR_REVERSION = 0.003  # daily pull of each curve factor back to 0 (half-life about 230 days)
FLOOR = 0.0005  # no synthetic yield goes below 0.05%
SPREAD_SD = 0.00015  # daily sd of each spread's shocks (about 1.5 bp)
SPREAD_REVERSION = 0.01  # daily pull of each spread back to its starting level
SPREAD_START = {"AAA10Y": 0.007, "BAA10Y": 0.018}  # others start at 1.5%
SPREAD_FLOOR = 0.001
FUTURES_START_PRICE = 110.0
FUTURES_NOISE_SD = 0.02  # daily noise on the futures price, in points
# True futures DV01 in $ per bp per contract, by the futures' Treasury series.
TRUE_FUTURES_DV01 = {"DGS5": 45.0, "DGS10": 60.0}
# ------------------------------------------------------------------------------------------------------


def spread_series_for(rating: str) -> str:
    """Return the spread series for a bond rating, such as "BBB-" for "BBB".

    Args:
        rating: The rating as written in BONDS, with or without + or - (e.g. "BBB-/Ba1").

    Returns:
        The spread series id from SPREAD_BY_RATING.

    Raises:
        ValueError: If the rating's key is not in SPREAD_BY_RATING.
    """
    key = rating_key(rating)
    if key not in SPREAD_BY_RATING:
        raise ValueError(f"rating {rating!r} (key {key!r}) has no spread series in SPREAD_BY_RATING")
    return SPREAD_BY_RATING[key]


def build_portfolio() -> SimPortfolio:
    """Return a portfolio with one position per entry of BONDS, priced by its rating's spread.

    Returns:
        A SimPortfolio with the positions in BONDS order.

    Raises:
        ValueError: If a bond's rating has no spread series in SPREAD_BY_RATING.
    """
    portfolio = SimPortfolio()
    for bond in BONDS:
        portfolio.add(bond, spread_series_for(bond.rating))
    return portfolio


def _base_curve(tenor: float) -> float:
    """Return the made-up base Treasury yield at a tenor: 1.5% at 3 months, rising to 3.0% at 30 years.

    The rise is even in log tenor, so the curve is steepest at the short end.

    Args:
        tenor: Tenor in years.

    Returns:
        The base yield in decimals.
    """
    lo, hi = np.log(0.25), np.log(30.0)
    return 0.015 + 0.015 * (np.log(tenor) - lo) / (hi - lo)


def _mean_reverting_path(rng: np.random.Generator, n: int, sd: float) -> np.ndarray:
    """Return a path of n days that starts at 0, takes Gaussian shocks of daily sd `sd`, and is pulled toward 0.

    Args:
        rng: The random generator to draw the shocks from.
        n: Number of days.
        sd: Daily standard deviation of the shocks.

    Returns:
        The path, one value per day, with the first day at 0.
    """
    shocks = rng.normal(0.0, sd, n)
    path = np.zeros(n)
    for t in range(1, n):
        path[t] = path[t - 1] * (1 - FACTOR_REVERSION) + shocks[t]
    return path


def synthetic_market(
    start: str,
    end: str,
    spread_series,
    futures: FuturesContract = ZF,
    curve_series=DEFAULT_CURVE,
    seed: int = SEED,
) -> pd.DataFrame:
    """Return made-up market data with the same layout as load_market_data(), one row per business day.

    THIS DATA IS SYNTHETIC. It is seeded random walks, not observed prices, so it has no real market
    meaning: the numbers show how the hedge code behaves, not what any bond or future did. Nothing is
    downloaded.

    The model: a level factor and a slope factor, each driven by Gaussian shocks and pulled back toward 0
    (see _mean_reverting_path), move a Treasury curve
    built on a base curve (see _base_curve). The yield at tenor T is base(T) + level + slope*(T-5)/25,
    floored at FLOOR. `tsy` is the curve at the futures contract's tenor, and `rf` is the curve at 3
    months. Each spread series is its own mean-reverting walk, with a starting level from SPREAD_START.
    The futures price falls by its true DV01 (TRUE_FUTURES_DV01, divided by the point value) for each bp
    `tsy` rises, plus a little noise. So a short futures position does offset the synthetic yield moves.

    Args:
        start: First date, "YYYY-MM-DD".
        end: Last date, "YYYY-MM-DD".
        spread_series: One spread series id (e.g. "BAA10Y"), or a sequence of ids, e.g.
            portfolio.spread_series. Each becomes a column named by its id. Repeated ids are kept once,
            in the order first given, as in load_market_data().
        futures: The futures contract. Its treasury_series sets `tsy`, its point_value scales the price.
        curve_series: FRED-style curve ids (see sim.curve), default DEFAULT_CURVE. Each becomes a column
            `curve_<id>`. None makes no curve columns.
        seed: Seed for numpy's default_rng. The same seed gives the same data.

    Returns:
        A DataFrame indexed by business day (index name "date") with columns `tsy`, `rf`, `fut`, one
        column per spread id, and one `curve_<id>` column per curve id (none when curve_series is None).
        Yields are decimals, as in load_market_data(). `df.attrs` is set as load_market_data() sets it:
        `curve_series` is the checked ids as a list, or None when curve_series is None. So
        HedgeSimulation accepts it.

    Raises:
        ValueError: If the futures' Treasury series has no true DV01 in TRUE_FUTURES_DV01, or
            curve_series is invalid (see check_curve).
    """
    if futures.treasury_series not in TRUE_FUTURES_DV01:
        raise ValueError(f"no true futures DV01 for {futures.treasury_series!r}; add it to TRUE_FUTURES_DV01")
    spreads = [spread_series] if isinstance(spread_series, str) else list(spread_series)
    spreads = list(dict.fromkeys(spreads))  # a repeated id is one column, so keep the first
    curve = None if curve_series is None else check_curve(curve_series)
    curve_cols = list(curve_columns(curve)) if curve else []

    index = pd.bdate_range(start, end)
    index.name = "date"
    n = len(index)
    rng = np.random.default_rng(seed)

    # the first day starts at the base curve: the factors begin at 0. Each factor is pulled back toward 0
    # (FACTOR_REVERSION) so the curve stays in a plausible range; a pure random walk drifted to the floor.
    level = _mean_reverting_path(rng, n, LEVEL_SD)
    slope = _mean_reverting_path(rng, n, SLOPE_SD)

    def curve_at(tenor: float) -> np.ndarray:
        """Return the synthetic yield at a tenor (years) on every day."""
        return np.maximum(_base_curve(tenor) + level + slope * (tenor - 5) / 25, FLOOR)

    tsy = curve_at(CURVE_TENORS[futures.treasury_series])
    data = {"tsy": tsy, "rf": curve_at(0.25)}

    # the futures price moves with tsy: a rise of 1bp lowers it by DV01 / point value
    d_bp = np.r_[0.0, np.diff(tsy)] * 10_000
    noise = rng.normal(0.0, FUTURES_NOISE_SD, n)
    noise[0] = 0.0
    step = -(TRUE_FUTURES_DV01[futures.treasury_series] / futures.point_value) * d_bp + noise
    step[0] = 0.0
    data["fut"] = FUTURES_START_PRICE + np.cumsum(step)

    for sid in spreads:  # each spread is its own mean-reverting walk
        start_level = SPREAD_START.get(sid, 0.015)
        shocks = rng.normal(0.0, SPREAD_SD, n)
        path = np.empty(n)
        path[0] = start_level
        for t in range(1, n):
            path[t] = max(path[t - 1] + SPREAD_REVERSION * (start_level - path[t - 1]) + shocks[t], SPREAD_FLOOR)
        data[sid] = path

    for sid, col in zip(curve or (), curve_cols):
        data[col] = curve_at(CURVE_TENORS[sid])

    df = pd.DataFrame(data, index=index)
    # set last: pandas operations can drop attrs. Same keys as load_market_data().
    df.attrs["treasury_series"] = futures.treasury_series
    df.attrs["futures_ticker"] = futures.ticker
    df.attrs["rf_series"] = "DGS3MO"
    df.attrs["spread_series"] = spreads
    df.attrs["curve_series"] = None if curve is None else list(curve)
    return df


def main() -> None:
    """Build the portfolio, run the hedge on synthetic data, print each position's result and save the outputs."""
    portfolio = build_portfolio()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    market = synthetic_market(START, END, portfolio.spread_series, FUTURES, CURVE_SERIES, SEED)
    config = HedgeConfig(FUTURES, REBALANCE_EVERY, COST_PER_CONTRACT, curve_series=CURVE_SERIES)
    out = HedgeSimulation(portfolio, market, config).run()
    summarize(out, f"Example portfolio of {len(portfolio)} bonds (synthetic data)", OUTPUT_DIR)
    out.to_csv(OUTPUT_DIR / "sim_results.csv")

    print("\nFinal value by position ($)")
    for position in portfolio:
        # with one position the engine adds no per-position columns, so the total is the position
        column = f"value[{position.name}]" if len(portfolio) > 1 else "value"
        print(f"  {position.name}: {out[column].iloc[-1]:,.2f}")


if __name__ == "__main__":
    main()
