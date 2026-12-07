"""Compare hedged and unhedged historical results for one corporate bond.

This is Brian's original sim, kept for reference. It is superseded by
`run_sim.py`. Known limits of this version:

- It books the futures contract-roll gaps (Yahoo's continuous ZF=F series
  jumps when the contract rolls) as hedge P&L.
- It includes roll days in the DV01 regression, so roll jumps can distort
  the futures DV01 estimate.

The `sim` package engine handles both of these (roll-day masking in
`sim.futures`, and roll charges via `HedgeConfig.charge_rolls`).
"""

from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bonds.risk import dv01
from bonds.tenor import years_between
from bonds.valuation import bond_price
from fred.fred_api import get_series

FACE_VALUE = 100_000
COUPON_RATE = 0.05
TERM_YEARS = 5
COUPON_FREQUENCY = 2
TREASURY_SERIES = "DGS5"
SPREAD_SERIES = "BAA10Y"
FUTURES_TICKER = "ZF=F"
FUTURES_POINT_VALUE = 1_000
FUTURES_DV01_WINDOW = 60
REBALANCE_EVERY = 21
COST_PER_CONTRACT = 2.50
START_DATE = "2020-01-02"
END_DATE = "2025-01-02"

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / Path(__file__).parent.name / Path(__file__).stem


def load_market_data(start=START_DATE, end=END_DATE):
    """Load rates and Treasury-futures closes, aligned on common trading dates."""
    import yfinance as yf

    treasury = get_series(TREASURY_SERIES, start=start, end=end)
    spread = get_series(SPREAD_SERIES, start=start, end=end)
    yahoo_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    futures = yf.download(
        FUTURES_TICKER,
        start=start,
        end=yahoo_end,
        auto_adjust=False,
        progress=False,
    )
    if futures.empty or "Close" not in futures:
        raise ValueError(f"Yahoo Finance returned no closing prices for {FUTURES_TICKER}.")
    close = futures["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.squeeze(axis=1)
    close = pd.to_numeric(close, errors="coerce").rename("futures_price")

    market_data = pd.concat(
        {
            "treasury_yield": treasury,
            "credit_spread": spread,
            "futures_price": close,
        },
        axis=1,
        sort=False,
    ).sort_index()
    market_data.index = pd.to_datetime(market_data.index).tz_localize(None)
    market_data = market_data.apply(pd.to_numeric, errors="coerce").dropna()
    market_data[["treasury_yield", "credit_spread"]] /= 100
    if market_data.empty:
        raise ValueError("No common dates are available for Treasury yields, spreads, and futures prices.")
    return market_data


def futures_dv01(market_data, window=FUTURES_DV01_WINDOW):
    """Estimate one five-year Treasury futures contract's dollar DV01.

    This regression estimate can be distorted by quarterly rolls in Yahoo's
    continuous futures series. It is intentionally not backfilled, so early
    observations are left unhedged until a full window is available.
    """
    if window < 2:
        raise ValueError("futures DV01 window must be at least 2 observations")
    required = {"treasury_yield", "futures_price"}
    missing = required.difference(market_data.columns)
    if missing:
        raise ValueError(f"market data is missing columns: {', '.join(sorted(missing))}")

    futures_change = market_data["futures_price"].diff() * FUTURES_POINT_VALUE
    yield_change_bp = market_data["treasury_yield"].diff() * 10_000
    beta = futures_change.rolling(window).cov(yield_change_bp) / yield_change_bp.rolling(window).var()
    estimate = -beta
    return estimate.where(estimate.gt(0) & np.isfinite(estimate))


def contracts_to_short(bond_dv01, contract_dv01):
    """Return the rounded number of five-year Treasury futures to short."""
    if not isfinite(bond_dv01) or bond_dv01 < 0:
        raise ValueError("bond DV01 must be finite and non-negative")
    if not isfinite(contract_dv01) or contract_dv01 <= 0:
        raise ValueError("futures DV01 must be finite and positive")
    return max(0, int(round(bond_dv01 / contract_dv01)))


def run_sim(
    market_data,
    futures_window=FUTURES_DV01_WINDOW,
    rebalance_every=REBALANCE_EVERY,
    cost_per_contract=COST_PER_CONTRACT,
):
    """Return daily bond value, cash flows, and hedged/unhedged portfolio P&L.

    The first market observation is treated as the purchase date. The bond's
    market yield is the five-year Treasury yield plus the Moody's Baa/10-year
    Treasury spread proxy. ZF futures are rebalanced using a rolling DV01
    estimate, with the position held before each close earning that day's P&L.
    """
    required = {"treasury_yield", "credit_spread", "futures_price"}
    missing = required.difference(market_data.columns)
    if missing:
        raise ValueError(f"market data is missing columns: {', '.join(sorted(missing))}")
    if rebalance_every < 1:
        raise ValueError("rebalance interval must be at least 1 observation")
    if cost_per_contract < 0:
        raise ValueError("cost per contract must be non-negative")

    data = market_data.loc[:, ["treasury_yield", "credit_spread", "futures_price"]].copy()
    data.index = pd.to_datetime(data.index)
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)
    data = data.apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    if data.empty:
        raise ValueError("market data has no complete observations")
    contract_dv01 = futures_dv01(data, window=futures_window)

    issue_date = data.index[0]
    maturity_date = issue_date + pd.DateOffset(years=TERM_YEARS)
    coupon_dates = []
    payment_date = maturity_date
    while payment_date > issue_date:
        coupon_dates.append(payment_date)
        payment_date -= pd.DateOffset(months=12 // COUPON_FREQUENCY)
    coupon_dates.sort()

    rows = []
    cash_balance = 0.0
    previous_date = issue_date
    previous_futures_price = None
    contracts_short = 0
    last_rebalance = None
    for date, quote in data.iterrows():
        market_yield = quote["treasury_yield"] + quote["credit_spread"]
        coupon_income = sum(
            FACE_VALUE * COUPON_RATE / COUPON_FREQUENCY
            for coupon_date in coupon_dates
            if previous_date < coupon_date <= date
        )
        principal_return = FACE_VALUE if previous_date < maturity_date <= date else 0.0
        cash_balance += coupon_income + principal_return

        years_remaining = max(years_between(date, maturity_date), 0.0)
        bond_dv01 = (
            dv01(FACE_VALUE, COUPON_RATE, years_remaining, market_yield, freq=COUPON_FREQUENCY)
            if date < maturity_date
            else 0.0
        )
        bond_value = (
            bond_price(
                FACE_VALUE,
                COUPON_RATE,
                years_remaining,
                market_yield,
                freq=COUPON_FREQUENCY,
            )
            if date < maturity_date
            else 0.0
        )
        futures_pnl = (
            -contracts_short
            * (quote["futures_price"] - previous_futures_price)
            * FUTURES_POINT_VALUE
            if previous_futures_price is not None
            else 0.0
        )
        contracts_held = contracts_short
        transaction_cost = 0.0
        estimated_contract_dv01 = contract_dv01.loc[date]
        if pd.notna(estimated_contract_dv01) and (
            last_rebalance is None or len(rows) - last_rebalance >= rebalance_every
        ):
            new_contracts = contracts_to_short(bond_dv01, estimated_contract_dv01)
            transaction_cost = abs(new_contracts - contracts_short) * cost_per_contract
            contracts_short = new_contracts
            last_rebalance = len(rows)

        rows.append(
            {
                "market_yield": market_yield,
                "bond_value": bond_value,
                "bond_dv01": bond_dv01,
                "futures_dv01": estimated_contract_dv01,
                "coupon_income": coupon_income,
                "principal_return": principal_return,
                "cash_balance": cash_balance,
                "portfolio_value": bond_value + cash_balance,
                "contracts_held": contracts_held,
                "contracts_short": contracts_short,
                "futures_pnl": futures_pnl,
                "transaction_cost": transaction_cost,
            }
        )
        previous_date = date
        previous_futures_price = quote["futures_price"]

    out = pd.DataFrame(rows, index=data.index)
    out.index.name = "date"
    out["pnl"] = out["portfolio_value"] - out["portfolio_value"].iloc[0]
    out["return_pct"] = out["pnl"] / out["portfolio_value"].iloc[0] * 100
    out["futures_cumulative_pnl"] = out["futures_pnl"].cumsum()
    out["transaction_costs_cumulative"] = out["transaction_cost"].cumsum()
    out["hedged_pnl"] = out["pnl"] + out["futures_cumulative_pnl"] - out["transaction_costs_cumulative"]
    out["hedged_portfolio_value"] = out["portfolio_value"].iloc[0] + out["hedged_pnl"]
    out["hedged_return_pct"] = out["hedged_pnl"] / out["portfolio_value"].iloc[0] * 100
    return out


def summarize(out):
    """Print the hedged-versus-unhedged comparison and save a value chart."""
    initial_value = out["portfolio_value"].iloc[0]
    final = out.iloc[-1]
    total_return = final["pnl"]

    print("Single-bond portfolio: hedged versus unhedged")
    print(f"Period: {out.index[0]:%Y-%m-%d} to {out.index[-1]:%Y-%m-%d}")
    print(f"Face value: ${FACE_VALUE:,.2f}")
    print(f"Annual coupon: {COUPON_RATE:.1%}; term: {TERM_YEARS} years")
    print(f"Yield proxy: five-year Treasury + Moody's Baa spread ({SPREAD_SERIES})")
    print(f"Futures hedge: short {FUTURES_TICKER}; {FUTURES_DV01_WINDOW}-observation rolling DV01")
    print(f"Market yield proxy at start: {out['market_yield'].iloc[0]:.2%}")
    print(f"Market yield proxy at end: {final['market_yield']:.2%}")
    print(f"Starting bond value: ${initial_value:,.2f}")
    print(f"Ending bond value: ${final['bond_value']:,.2f}")
    print(f"Coupons received: ${out['coupon_income'].sum():,.2f}")
    print(f"Principal returned: ${out['principal_return'].sum():,.2f}")
    print(f"Ending portfolio value: ${final['portfolio_value']:,.2f}")
    print(f"Unhedged P&L: ${total_return:,.2f} ({final['return_pct']:.2f}%)")
    print(f"Futures P&L: ${final['futures_cumulative_pnl']:,.2f}")
    print(f"Hedge transaction costs: ${final['transaction_costs_cumulative']:,.2f}")
    print(f"Hedged P&L: ${final['hedged_pnl']:,.2f} ({final['hedged_return_pct']:.2f}%)")
    print(f"Hedge impact versus unhedged: ${final['hedged_pnl'] - total_return:,.2f}")

    fig, ax = plt.subplots()
    out["portfolio_value"].plot(ax=ax, label="Bond value + cash")
    out["hedged_portfolio_value"].plot(ax=ax, label="Bond + cash + futures")
    ax.axhline(initial_value, color="grey", lw=0.8, linestyle="--", label="Initial value")
    ax.set_title("One $100,000 face-value corporate bond: hedged vs. unhedged")
    ax.set_ylabel("Portfolio value ($)")
    ax.legend()
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "pnl.png", dpi=150)
    plt.close(fig)


def main():
    market_data = load_market_data()
    results = run_sim(market_data)
    summarize(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "sim_results.csv")
    print(f"\nSaved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()