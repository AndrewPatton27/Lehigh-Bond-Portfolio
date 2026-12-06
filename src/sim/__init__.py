"""Treasury futures hedge simulation: market data, futures contracts, the bond portfolio, the hedge engine and the report.

The names below are re-exported here; the modules hold the details.
"""

from .curve import CURVE_TENORS, DEFAULT_CURVE, curve_yield
from .engine import HedgeConfig, HedgeSimulation
from .futures import ZF, ZN, FuturesContract, contracts_to_short, find_roll_dates, futures_dv01
from .market import load_market_data
from .portfolio import DEFAULT_SPREAD_BY_RATING, Position, SimPortfolio, portfolio_from_table, rating_key
from .report import hedge_effectiveness, pnl_sources, stats_table, summarize

__all__ = [
    "CURVE_TENORS",
    "DEFAULT_CURVE",
    "DEFAULT_SPREAD_BY_RATING",
    "ZF",
    "ZN",
    "FuturesContract",
    "HedgeConfig",
    "HedgeSimulation",
    "Position",
    "SimPortfolio",
    "contracts_to_short",
    "curve_yield",
    "find_roll_dates",
    "futures_dv01",
    "hedge_effectiveness",
    "load_market_data",
    "pnl_sources",
    "portfolio_from_table",
    "rating_key",
    "stats_table",
    "summarize",
]
