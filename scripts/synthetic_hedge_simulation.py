"""Illustrate a four-year bond and futures hedge with entirely synthetic data."""

import pandas as pd

from bonds.risk import dv01
from bonds.valuation import bond_price

FACE_VALUE = 1_000_000
COUPON_RATE = 0.05
TERM_YEARS = 4
COUPON_FREQUENCY = 2

# Invented Treasury yields at purchase and at the end of each year.
SYNTHETIC_TREASURY_YIELDS = (0.05, 0.045, 0.055, 0.0475, 0.0425)
INITIAL_FUTURES_PRICE = 110.0
FUTURES_DV01 = 45.0
FUTURES_POINT_VALUE = 1_000
COST_PER_CONTRACT = 2.50


def run_simulation():
    """Return one table of synthetic rates, hedge positions, and portfolio P&L."""
    initial_bond_value = bond_price(
        FACE_VALUE, COUPON_RATE, TERM_YEARS, SYNTHETIC_TREASURY_YIELDS[0], freq=COUPON_FREQUENCY
    )
    bond_cash = 0.0
    futures_cumulative_pnl = 0.0
    cumulative_cost = 0.0
    contracts_short = 0
    previous_futures_price = None
    previous_yield = None
    rows = []

    for year, treasury_yield in enumerate(SYNTHETIC_TREASURY_YIELDS):
        years_remaining = TERM_YEARS - year
        if years_remaining:
            bond_value = bond_price(
                FACE_VALUE,
                COUPON_RATE,
                years_remaining,
                treasury_yield,
                freq=COUPON_FREQUENCY,
            )
            bond_dv01 = dv01(
                FACE_VALUE,
                COUPON_RATE,
                years_remaining,
                treasury_yield,
                freq=COUPON_FREQUENCY,
            )
        else:
            bond_value = 0.0
            bond_dv01 = 0.0

        futures_price = (
            INITIAL_FUTURES_PRICE
            if previous_futures_price is None
            else previous_futures_price
            - FUTURES_DV01
            * (treasury_yield - previous_yield) * 10_000 # basis point change
            / FUTURES_POINT_VALUE
        )
        contracts_held = contracts_short
        futures_pnl = (
            -contracts_held * (futures_price - previous_futures_price) * FUTURES_POINT_VALUE
            if previous_futures_price is not None
            else 0.0
        )

        coupon_cash = FACE_VALUE * COUPON_RATE if year else 0.0
        principal_return = FACE_VALUE if year == TERM_YEARS else 0.0
        bond_cash += coupon_cash + principal_return
        futures_cumulative_pnl += futures_pnl

        target_contracts = round(bond_dv01 / FUTURES_DV01)
        rebalance_cost = abs(target_contracts - contracts_short) * COST_PER_CONTRACT
        cumulative_cost += rebalance_cost
        contracts_short = target_contracts

        unhedged_pnl = bond_value + bond_cash - initial_bond_value
        hedged_pnl = unhedged_pnl + futures_cumulative_pnl - cumulative_cost
        rows.append(
            {
                "year": year,
                "years_remaining": years_remaining,
                "treasury_yield": treasury_yield,
                "bond_value": bond_value,
                "bond_dv01": bond_dv01,
                "futures_price": futures_price,
                "futures_dv01": FUTURES_DV01,
                "contracts_held": contracts_held,
                "contracts_short_after_rebalance": contracts_short,
                "coupon_cash": coupon_cash,
                "principal_return": principal_return,
                "futures_pnl": futures_pnl,
                "rebalance_cost": rebalance_cost,
                "unhedged_pnl": unhedged_pnl,
                "hedged_pnl": hedged_pnl,
            }
        )
        previous_futures_price = futures_price
        previous_yield = treasury_yield

    return pd.DataFrame(rows)


def main():
    results = run_simulation()
    print("Synthetic four-year bond and futures hedge (all rates and futures data are invented)")
    print(
        results.to_string(
            index=False,
            formatters={
                "treasury_yield": "{:.2%}".format,
                "bond_value": "${:,.0f}".format,
                "bond_dv01": "${:,.2f}".format,
                "futures_price": "{:.3f}".format,
                "futures_dv01": "${:,.2f}".format,
                "coupon_cash": "${:,.0f}".format,
                "principal_return": "${:,.0f}".format,
                "futures_pnl": "${:,.0f}".format,
                "rebalance_cost": "${:,.2f}".format,
                "unhedged_pnl": "${:,.0f}".format,
                "hedged_pnl": "${:,.0f}".format,
            },
        )
    )


if __name__ == "__main__":
    main()