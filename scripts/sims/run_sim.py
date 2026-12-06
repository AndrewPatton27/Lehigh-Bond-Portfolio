"""Hedge one made-up corporate bond with 5-year Treasury futures (ZF) and compare hedged and unhedged P&L.

The logic lives in `src/sim` (the `sim` package). This script only sets the bond and the
settings, then calls the package. Run from anywhere with `python scripts/sims/run_sim.py`.
Needs `FRED_API_KEY` in the repo root `.env`.
Market data is cached in `data/raw/`; delete the file (or pass refresh=True) to download it again.
The bond is priced at the Treasury yield at its remaining maturity, read off the Treasury curve
(CURVE_SERIES), plus the BAA10Y spread. The futures series (DGS5) only sets the hedge's DV01 regression.
Writes `pnl.png`, `pnl_breakdown.png` and `sim_results.csv` to `outputs/sims/run_sim/`.
"""

from pathlib import Path

import pandas as pd

from bonds.bond import Bond
from sim import (
    DEFAULT_CURVE,
    ZF,
    HedgeConfig,
    HedgeSimulation,
    Position,
    SimPortfolio,
    load_market_data,
    summarize,
)

START, END = "2020-01-02", "2025-01-02"  # same window as scripts/sims/1msimulation.py

# Same bond as scripts/sims/1msimulation.py: 5% semiannual coupon, $100,000 face, 5 years to maturity from START
BOND = Bond("Example Corp", 0.05, pd.Timestamp(START) + pd.DateOffset(years=5), face=100_000)
# Moody's Baa yield minus the 10-year Treasury yield, as in scripts/sims/1msimulation.py. FRED has its full history;
# the ICE BofA OAS series (e.g. BAMLC0A3CA) only keep 3 years since April 2026. Stored in a column named after the id.
SPREAD_SERIES = "BAA10Y"
TREASURY_SERIES = ZF.treasury_series  # DGS5, only the futures' series: it sets the DV01 regression, not the price
# The bond is priced at the Treasury yield at its remaining maturity, read off this curve, plus SPREAD_SERIES.
# The credit spread is the same at every maturity. Set to None to price off DGS5 like scripts/sims/1msimulation.py.
CURVE_SERIES = DEFAULT_CURVE
FUTURES_TICKER = ZF.ticker  # ZF=F, the 5-year Treasury future
REBALANCE_EVERY = 21
COST_PER_CONTRACT = 2.50
# Each quarterly roll closes and reopens the short, charged at COST_PER_CONTRACT per contract per side.
# False matches scripts/sims/1msimulation.py, which charges no roll cost.
CHARGE_ROLLS = True

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / Path(__file__).parent.name / Path(__file__).stem
CACHE_DIR = ROOT / "data" / "raw"


def run(market: pd.DataFrame) -> pd.DataFrame:
    """Run the hedge simulation of BOND with the settings above.

    Args:
        market: Market data from load_market_data() with the SPREAD_SERIES column and,
            when CURVE_SERIES is set, the curve_<id> columns.

    Returns:
        The results of HedgeSimulation.run(), one row per trading day.
    """
    portfolio = SimPortfolio([Position(BOND, SPREAD_SERIES)])
    config = HedgeConfig(ZF, REBALANCE_EVERY, COST_PER_CONTRACT, curve_series=CURVE_SERIES, charge_rolls=CHARGE_ROLLS)
    return HedgeSimulation(portfolio, market, config).run()


def main() -> None:
    """Load the data, run the simulation, print the summary and save the results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    market = load_market_data(START, END, SPREAD_SERIES, TREASURY_SERIES, FUTURES_TICKER,
                              cache_dir=CACHE_DIR, curve_series=CURVE_SERIES)
    results = run(market)
    summarize(results, BOND.name, OUTPUT_DIR)
    results.to_csv(OUTPUT_DIR / "sim_results.csv")


if __name__ == "__main__":
    main()
