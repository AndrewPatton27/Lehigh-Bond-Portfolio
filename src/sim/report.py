"""Report on a hedge simulation: P&L statistics, the P&L by source, and two charts.

The charts are saved as PNG files. Printing and charts are kept together so a script needs one call.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bonds.valuation import sharpe_ratio


def stats_table(out: pd.DataFrame) -> pd.DataFrame:
    """Return the total P&L, daily P&L spread, worst day, drawdown and Sharpe ratio of each portfolio.

    Args:
        out: Results from HedgeSimulation.run().

    Returns:
        A DataFrame with one row per portfolio (`unhedged`, `hedged`) and the columns
        `total P&L ($)`, `daily P&L std ($)`, `worst day ($)`, `max drawdown ($)` and `Sharpe ratio`.
    """
    daily = out[["unhedged", "hedged"]].diff().dropna()
    return pd.DataFrame({
        "total P&L ($)": out[["unhedged", "hedged"]].iloc[-1],
        "daily P&L std ($)": daily.std(),
        "worst day ($)": daily.min(),
        "max drawdown ($)": (out[["unhedged", "hedged"]] - out[["unhedged", "hedged"]].cummax()).min(),
        "Sharpe ratio": pd.Series({c: sharpe_ratio(out, c) for c in ["unhedged", "hedged"]}),
    })


def pnl_sources(out: pd.DataFrame) -> pd.DataFrame:
    """Return the total P&L of each portfolio split by where it came from.

    Args:
        out: Results from HedgeSimulation.run().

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


def hedge_effectiveness(out: pd.DataFrame) -> pd.Series:
    """Return how well the futures hedge did over the whole run.

    Daily P&L is the day change in the cumulative `unhedged` or `hedged` column.
    The futures offset is the share of the yield effect that the futures P&L cancels.

    Args:
        out: Results from HedgeSimulation.run().

    Returns:
        A Series with these entries. Returns are decimals of `start_value`; P&L is in $.
        `start_value` is the bond value on the first day. `unhedged_return` and `hedged_return`
        are the final cumulative P&L over it. `variance_cut` is 1 minus the variance of the
        hedged daily P&L over the variance of the unhedged daily P&L. `carry` is coupon cash
        plus time pnl, `yield_effect` the rate P&L, `spread_effect` the spread P&L, `futures_pnl`
        the futures P&L and `cost` the trading costs. `futures_offset` is -futures_pnl / yield_effect.
        `yield_variance_removed` is 1 minus the variance of rate plus futures P&L over the variance
        of rate P&L (rows after the first). `max_drawdown_unhedged` and `max_drawdown_hedged` are
        the worst drop below a running peak, in $ (zero or negative). `contracts_at_start` is the
        first nonzero number of contracts short (0 if never hedged). Ratios are NaN when the
        variance or yield effect they divide by is 0.
    """
    start_value = float(out.value.iloc[0])
    daily_unhedged = out.unhedged.diff().dropna()
    daily_hedged = out.hedged.diff().dropna()
    rate = out.rate_pnl.iloc[1:]  # the first row has no previous day, so it is left out of the variances
    rate_hedged = (out.rate_pnl + out.fut_pnl).iloc[1:]
    yield_effect = float(out.rate_pnl.sum())
    futures_pnl = float(out.fut_pnl.sum())
    short_days = out.contracts_short[out.contracts_short != 0]

    def ratio(numerator: float, denominator: float) -> float:
        """Return numerator / denominator, or NaN when the denominator is 0."""
        return numerator / denominator if denominator != 0 else np.nan

    return pd.Series({
        "start_value": start_value,
        "unhedged_return": float(out.unhedged.iloc[-1]) / start_value,
        "hedged_return": float(out.hedged.iloc[-1]) / start_value,
        "variance_cut": 1 - ratio(daily_hedged.var(), daily_unhedged.var()),
        "carry": float((out.carry + out.time_pnl).sum()),
        "yield_effect": yield_effect,
        "spread_effect": float(out.spread_pnl.sum()),
        "futures_pnl": futures_pnl,
        "cost": float(out.cost.sum()),
        "futures_offset": ratio(-futures_pnl, yield_effect),
        "yield_variance_removed": 1 - ratio(rate_hedged.var(), rate.var()),
        "max_drawdown_unhedged": float((out.unhedged - out.unhedged.cummax()).min()),
        "max_drawdown_hedged": float((out.hedged - out.hedged.cummax()).min()),
        "contracts_at_start": float(short_days.iloc[0]) if len(short_days) else 0.0,
    })


def summarize(out: pd.DataFrame, title: str, output_dir: Path, show: bool = True) -> None:
    """Print the P&L statistics and save the two charts to `output_dir`.

    The charts are `pnl.png` (portfolio value) and `pnl_breakdown.png` (hedged P&L by source).

    Args:
        out: Results from HedgeSimulation.run().
        title: Name shown in the chart titles, such as a bond's name or "Portfolio".
        output_dir: Folder for the charts. It is created if missing.
        show: Whether to open the charts with plt.show().
    """
    stats = stats_table(out)
    print(stats.round({"total P&L ($)": 0, "daily P&L std ($)": 0, "worst day ($)": 0,
                       "max drawdown ($)": 0, "Sharpe ratio": 2}))
    print("\nTotal P&L by source ($)")
    print(pnl_sources(out).round(0))
    print("\nFutures roll days:", ", ".join(d.strftime("%Y-%m-%d") for d in out.index[out.roll]))

    initial_value = out.portfolio_value.iloc[0]
    print(f"\nStarting portfolio value: ${initial_value:,.2f}")
    print(f"Ending portfolio value, unhedged: ${out.portfolio_value.iloc[-1]:,.2f}")
    print(f"Ending portfolio value, hedged: ${out.hedged_portfolio_value.iloc[-1]:,.2f}")

    start, end = out.index[0].strftime("%Y-%m-%d"), out.index[-1].strftime("%Y-%m-%d")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ax = out[["portfolio_value", "hedged_portfolio_value"]].rename(
        columns={"portfolio_value": "Bond value + cash", "hedged_portfolio_value": "Bond + cash + futures"}
    ).plot(title=f"{title}: portfolio value, {start} to {end}")
    ax.axhline(initial_value, color="grey", lw=0.8, linestyle="--", label="Initial value")
    ax.legend()
    ax.set_ylabel("Portfolio value ($)")
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_dir / "pnl.png", dpi=150)

    ax2 = out[["hedged_carry", "hedged_rate", "hedged_spread", "hedged_cost"]].plot(
        title=f"{title}: hedged P&L by source")
    ax2.set_ylabel("$")
    ax2.axhline(0, color="grey", lw=0.8)
    fig2 = ax2.get_figure()
    fig2.tight_layout()
    fig2.savefig(output_dir / "pnl_breakdown.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)  # the charts are saved; close them so repeated calls do not pile up figures
    plt.close(fig2)
