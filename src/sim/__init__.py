"""Treasury futures hedge simulation: market data, futures contracts, the bond portfolio, the hedge engine and the report.

The names below are re-exported here; the modules hold the details. The Bloomberg and backtest
helpers are re-exported too, so `from sim import ...` covers the scripts' needs.
"""

from .backtest import (
    EXTRA_METRICS,
    METRICS,
    PLACEHOLDER_PERIODS,
    anchored_spread,
    backtest_table,
    compare_sources,
    load_team_numbers,
    run_period,
)
from .bloomberg import (
    accrued_interest,
    align_to_market,
    clean_price,
    credit_compare,
    curve_spread,
    format_bloomberg_export,
    load_bond_data,
    price_check,
    resolve_spread_source,
)
from .curve import CURVE_TENORS, DEFAULT_CURVE, check_curve, curve_columns, curve_yield
from .engine import HedgeConfig, HedgeSimulation
from .futures import ZF, ZN, FuturesContract, contracts_to_short, find_roll_dates, futures_dv01
from .market import load_market_data
from .portfolio import DEFAULT_SPREAD_BY_RATING, Position, SimPortfolio, portfolio_from_table, rating_key
from .report import hedge_effectiveness, pnl_sources, stats_table, summarize

__all__ = [
    "CURVE_TENORS",
    "DEFAULT_CURVE",
    "DEFAULT_SPREAD_BY_RATING",
    "EXTRA_METRICS",
    "METRICS",
    "PLACEHOLDER_PERIODS",
    "ZF",
    "ZN",
    "FuturesContract",
    "HedgeConfig",
    "HedgeSimulation",
    "Position",
    "SimPortfolio",
    "accrued_interest",
    "align_to_market",
    "anchored_spread",
    "backtest_table",
    "check_curve",
    "clean_price",
    "compare_sources",
    "contracts_to_short",
    "credit_compare",
    "curve_columns",
    "curve_spread",
    "curve_yield",
    "find_roll_dates",
    "format_bloomberg_export",
    "futures_dv01",
    "hedge_effectiveness",
    "load_bond_data",
    "load_market_data",
    "load_team_numbers",
    "pnl_sources",
    "portfolio_from_table",
    "price_check",
    "rating_key",
    "resolve_spread_source",
    "run_period",
    "stats_table",
    "summarize",
]
