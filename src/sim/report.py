"""Report on a hedge simulation: P&L statistics, the P&L by source, and two charts.

The charts are saved as PNG files. Printing and charts are kept together so a script needs one call.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bonds.tenor import years_between
from bonds.valuation import TRADING_DAYS, sharpe_ratio


def _has_leverage(out: pd.DataFrame) -> bool:
    """Return True when the run was levered (the engine adds a `financing` column then)."""
    return "financing" in out.columns


def _sharpe(out: pd.DataFrame, column: str) -> float:
    """Return the annualised Sharpe ratio of a cumulative P&L column, on NAV for a levered run.

    An unlevered run uses bonds.valuation.sharpe_ratio, unchanged. A levered run's P&L already
    has the financing taken off, so dividing it by the gross bond value would count the financing
    twice. Here each day's return is its P&L over the equity at the previous day (NAV plus the
    cumulative P&L), and the excess is that return minus rf times the year fraction, as
    sharpe_ratio does. Like the return series it uses, the Sharpe starts from the second day.

    Args:
        out: Results from HedgeSimulation.run(). A levered run needs `out.attrs["nav"]`.
        column: The cumulative P&L column, such as "unhedged" or "hedged".

    Returns:
        The mean excess return over its standard deviation, times the square root of TRADING_DAYS.
        NaN (with no warning) when the standard deviation is 0 or there are fewer than two returns.
    """
    if not _has_leverage(out):
        return sharpe_ratio(out, column)
    nav = float(out.attrs["nav"])
    cumulative = out[column]
    dates = out.index
    years = pd.Series([np.nan] + [years_between(a, b) for a, b in zip(dates[:-1], dates[1:])], index=dates)
    equity = nav + cumulative.shift(1)  # NAV plus the cumulative P&L at the previous day
    rf_return = out["rf"].shift(1) * years  # the annual risk-free rate over the years since the previous row
    excess = (cumulative.diff() / equity - rf_return).dropna()
    std = excess.std()
    # same guard as sharpe_ratio: identical returns leave float noise in std, and NaN fails the test too
    if not std > 1e-12 * excess.abs().max():
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def _with_zero_start(cumulative: np.ndarray) -> np.ndarray:
    """Return cumulative P&L with a 0 in front, so the first day is measured from zero.

    Args:
        cumulative: Cumulative P&L, one row per day, as a 1-D array or one column per portfolio.

    Returns:
        The same values with one extra leading row of 0.
    """
    return np.concatenate([np.zeros((1,) + cumulative.shape[1:]), cumulative])


def _daily_pnl(cumulative: np.ndarray) -> np.ndarray:
    """Return the daily P&L of a cumulative P&L column, with the first day measured from 0.

    The first reported day's P&L (for example the cost of opening the hedge) is kept. A day
    change alone would drop it, so the variance and the worst day would miss that cost.

    Args:
        cumulative: Cumulative P&L, one row per day, as a 1-D array or one column per portfolio.

    Returns:
        One row per day, the same length as `cumulative`.
    """
    return np.diff(_with_zero_start(cumulative), axis=0)


def _max_drawdown(cumulative: np.ndarray) -> np.ndarray:
    """Return the worst drop below a running peak, with the peak starting at 0.

    The 0 before the first day is the first peak, so a loss on the first day counts as a drawdown.

    Args:
        cumulative: Cumulative P&L, one row per day, as a 1-D array or one column per portfolio.

    Returns:
        The worst drawdown in $ (zero or negative), one value per column.
    """
    values = _with_zero_start(cumulative)
    return (values - np.maximum.accumulate(values, axis=0)).min(axis=0)


def stats_table(out: pd.DataFrame) -> pd.DataFrame:
    """Return the total P&L, daily P&L spread, worst day, drawdown and Sharpe ratio of each portfolio.

    The daily P&L and the drawdowns count the first reported day from a 0 start, so its cost is
    included (see _daily_pnl). The 0 baseline means the first day's opening trade cost is part of
    the hedged daily P&L std, worst day and max drawdown; this is intended, and the numbers are
    not changed to leave it out.

    A levered run's Sharpe is on NAV, and like the return series it starts from the second day
    (see _sharpe). An unlevered Sharpe is the bonds.valuation.sharpe_ratio.

    Args:
        out: Results from HedgeSimulation.run().

    Returns:
        A DataFrame with one row per portfolio (`unhedged`, `hedged`) and the columns
        `total P&L ($)`, `daily P&L std ($)`, `worst day ($)`, `max drawdown ($)` and `Sharpe ratio`.
    """
    cols = ["unhedged", "hedged"]
    cumulative = out[cols].to_numpy(dtype=float)
    daily = pd.DataFrame(_daily_pnl(cumulative), columns=cols)
    return pd.DataFrame({
        "total P&L ($)": out[cols].iloc[-1],
        "daily P&L std ($)": daily.std(),
        "worst day ($)": daily.min(),
        "max drawdown ($)": pd.Series(_max_drawdown(cumulative), index=cols),
        "Sharpe ratio": pd.Series({c: _sharpe(out, c) for c in cols}),
    })


def pnl_sources(out: pd.DataFrame) -> pd.DataFrame:
    """Return the total P&L of each portfolio split by where it came from.

    Args:
        out: Results from HedgeSimulation.run().

    Returns:
        A DataFrame with one row per source (carry and time, rate moves, spread
        moves, costs, financing if the run is levered, total) and columns `unhedged`
        and `hedged`. For the hedged column, the rate row is the bond's rate P&L plus
        the futures P&L. Financing is a cost, so its P&L is negative.
    """
    last = out.iloc[-1]
    unhedged = {"carry and time": last.hedged_carry, "rate moves": out.rate_pnl.sum(),
                "spread moves": last.hedged_spread, "costs": 0.0}
    hedged = {"carry and time": last.hedged_carry, "rate moves": last.hedged_rate,
              "spread moves": last.hedged_spread, "costs": last.hedged_cost}
    if _has_leverage(out):
        financing = -float(out.financing.sum())  # the loan's interest is a cost in both portfolios
        unhedged["financing"] = financing
        hedged["financing"] = financing
    table = pd.DataFrame({"unhedged": unhedged, "hedged": hedged})
    table.loc["total"] = table.sum()
    return table


def hedge_effectiveness(out: pd.DataFrame) -> pd.Series:
    """Return how well the futures hedge did over the whole run.

    Daily P&L is the day change in the cumulative `unhedged` or `hedged` column, with the
    first reported day measured from 0, so its P&L (and cost) is included. The 0 baseline means
    the first day's opening trade cost is part of the hedged daily P&L variance (`variance_cut`)
    and of `max_drawdown_hedged`. The yield-variance figures leave the cost out, as they only use
    the rate P&L. The futures offset is the share of the yield effect that the futures P&L cancels.

    Args:
        out: Results from HedgeSimulation.run(). If it has a `financing` column (a levered run),
            `out.attrs["nav"]` must be set too.

    Returns:
        A Series with these entries. Returns are decimals of `start_value`; P&L is in $.
        `start_value` is the bond value on the first day. `unhedged_return` and `hedged_return`
        are the final cumulative P&L over it. `variance_cut` is 1 minus the variance of the
        hedged daily P&L over the variance of the unhedged daily P&L. `carry` is coupon cash
        plus time pnl, `yield_effect` the rate P&L, `spread_effect` the spread P&L, `futures_pnl`
        the futures P&L and `cost` the trading costs. `futures_offset` is -futures_pnl / yield_effect.
        `yield_variance_removed` is 1 minus the variance of rate plus futures P&L over the variance
        of rate P&L (rows after the first). `max_drawdown_unhedged` and `max_drawdown_hedged` are
        the worst drop below a running peak, in $ (zero or negative), with the peak starting at 0.
        `contracts_at_start` is the first nonzero number of contracts short (0 if never hedged).
        Ratios are NaN when the variance or yield effect they divide by is 0.

        Levered runs (a `financing` column) add: `nav` (the equity, from `out.attrs["nav"]`),
        `financing` (the total interest paid, in $), `unhedged_return_on_nav` and
        `hedged_return_on_nav` (the final cumulative P&L over `nav`).
    """
    start_value = float(out.value.iloc[0])
    daily_unhedged = pd.Series(_daily_pnl(out.unhedged.to_numpy(dtype=float)))
    daily_hedged = pd.Series(_daily_pnl(out.hedged.to_numpy(dtype=float)))
    rate = out.rate_pnl.iloc[1:]  # the first row has no previous day, so it is left out of the variances
    rate_hedged = (out.rate_pnl + out.fut_pnl).iloc[1:]
    yield_effect = float(out.rate_pnl.sum())
    futures_pnl = float(out.fut_pnl.sum())
    short_days = out.contracts_short[out.contracts_short != 0]

    def ratio(numerator: float, denominator: float) -> float:
        """Return numerator / denominator, or NaN when the denominator is 0."""
        return numerator / denominator if denominator != 0 else np.nan

    values = {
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
        "max_drawdown_unhedged": float(_max_drawdown(out.unhedged.to_numpy(dtype=float))),
        "max_drawdown_hedged": float(_max_drawdown(out.hedged.to_numpy(dtype=float))),
        "contracts_at_start": float(short_days.iloc[0]) if len(short_days) else 0.0,
    }
    if _has_leverage(out):
        nav = float(out.attrs["nav"])
        values.update({
            "nav": nav,
            "financing": float(out.financing.sum()),
            "unhedged_return_on_nav": ratio(float(out.unhedged.iloc[-1]), nav),
            "hedged_return_on_nav": ratio(float(out.hedged.iloc[-1]), nav),
        })
    return pd.Series(values)


def summarize(out: pd.DataFrame, title: str, output_dir: Path, show: bool = True) -> None:
    """Print the P&L statistics and save the two charts to `output_dir`.

    The charts are `pnl.png` (portfolio value) and `pnl_breakdown.png` (hedged P&L by source;
    the financing line is added when the run is levered). A levered run also prints the NAV
    and the returns on it.

    Args:
        out: Results from HedgeSimulation.run().
        title: Name shown in the chart titles, such as a bond's name or "Portfolio".
        output_dir: Folder for the charts. It is created if missing.
        show: Whether to open the charts with plt.show(). Scripts that loop over many runs
            pass False so no window blocks the loop.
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
    if _has_leverage(out):
        nav = float(out.attrs["nav"])
        print(f"NAV (equity): ${nav:,.2f}")
        print(f"Return on NAV, unhedged: {out.unhedged.iloc[-1] / nav:.2%}")
        print(f"Return on NAV, hedged: {out.hedged.iloc[-1] / nav:.2%}")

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

    breakdown = ["hedged_carry", "hedged_rate", "hedged_spread", "hedged_cost"]
    if "hedged_financing" in out.columns:
        breakdown.append("hedged_financing")
    ax2 = out[breakdown].plot(title=f"{title}: hedged P&L by source")
    ax2.set_ylabel("$")
    ax2.axhline(0, color="grey", lw=0.8)
    fig2 = ax2.get_figure()
    fig2.tight_layout()
    fig2.savefig(output_dir / "pnl_breakdown.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)  # the charts are saved; close them so repeated calls do not pile up figures
    plt.close(fig2)
