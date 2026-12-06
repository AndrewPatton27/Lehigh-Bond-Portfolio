# Lehigh-Bond-Portfolio
Lehigh Quant Club bond portfolio project 2026

Hedging the interest-rate risk of a 2x-levered investment-grade corporate bond
portfolio with CME 5-year (ZF) and 10-year (ZN) Treasury futures, and measuring the
fund's net yield after costs.

## Setup

Requires Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate
pip install -e .                # installs the packages in src/ plus requirements.txt
```

FRED API key (free: https://fredaccount.stlouisfed.org/apikeys): copy `.env.example`
to `.env` in the repo root and fill in `FRED_API_KEY`. `.env` is git-ignored; never
commit a real key.

Run a script from the repo root, for example:

```
python scripts/sims/run_sim.py
```

Scripts save their output to `outputs/<folder>/<script name>/`. `scripts/README.md` lists every script.

## File structure

```
src/                     installable packages (pip install -e .)
  bonds/
    bond.py              Bond class (one position) and bond_from_row()
    bondAlternate.py     alternate Bond class (work in progress)
    portfolio.py         Portfolio: a list of Bond; add_table(), get_value(), get_dv01()
    valuation.py         cash_flows(), present_value(), bond_price(), ytm(), sharpe_ratio()
    risk.py              modified_duration(), dv01() (reprice), dv01_linear() (duration approx.)
    tenor.py             years_between(), years_to_maturity()
    data.py              load_bonds(): read the bond table CSV
    credit.py            implied_default_probability(): default odds implied by a credit spread
  fred/
    fred_api.py          FRED helper: get_series(), get_latest(), get_dataset(), clean_dataset(), ...
  rates/
    treasury_curve.py    treasury_curve(), treasury_yield(), spread()
  sim/                   hedge simulation library (used by the scripts in scripts/sims/)
    market.py            load_market_data(): Treasury yield, spreads, T-bill rate, futures prices and
                         (optional) the Treasury curve, cached in data/raw/
    curve.py             CURVE_TENORS, DEFAULT_CURVE (3M to 30Y FRED series), curve_yield(): Treasury
                         yield at any maturity by linear interpolation
    futures.py           FuturesContract, ZF and ZN, find_roll_dates(), futures_dv01(), contracts_to_short()
    portfolio.py         Position (bond + spread series), SimPortfolio, portfolio_from_table()
    engine.py            HedgeConfig, HedgeSimulation.run(start=None): daily hedged vs unhedged P&L
                         (start: earlier rows only feed the futures DV01 estimate; rolls cost 2 trades);
                         with curve_series set, each bond is priced at the curve yield at its remaining
                         maturity plus its spread
    report.py            stats_table(), pnl_sources(), hedge_effectiveness(), summarize()
scripts/                 runnable scripts (see scripts/README.md)
  sims/
    run_sim.py           hedges one made-up corporate bond with ZF futures; hedged vs unhedged P&L and
                         total portfolio value. Same bond, dates and rebalancing as 1msimulation.py, but
                         priced off the Treasury curve at the bond's remaining maturity (set
                         CURVE_SERIES = None to price off DGS5 like 1msimulation.py), with the
                         quarterly ZF=F contract rolls handled and charged as trades (CHARGE_ROLLS)
    example_sim.py       hedges a made-up portfolio of bonds with ZF futures on synthetic data (no downloads, no API key)
    finance_findings.py  re-runs the Finance team's AT&T 4.35% 2029 ZN-hedged backtest (2022, Jan-Jun
                         2020, March 2020) and checks their market findings against FRED
    1msimulation.py      hedged vs unhedged historical results for one bond
  plots/                 spreads.py (corporate OAS by rating), yield-curve.py, t_rates.py (5Y/10Y and SOFR)
  tests/                 bonds_live_demo.py (price vs yield), ytm_test.py (ytm() check), zn.py (ZN=F prices)
outputs/<folder>/<script name>/   charts and CSVs each script writes
pyproject.toml           package config (setuptools, src layout)
requirements.txt         pinned runtime dependencies
.env.example             template for .env
```

Import from the packages directly, for example
`from bonds.valuation import bond_price` or `from fred.fred_api import get_series`.
Do not add `sys.path` hacks or `from src. ...` imports.

## Conventions

Units
- Coupons, yields and spreads are **decimals**: 0.05 means 5%. `load_bonds()` turns
  the table's `Coupon (%)` column into a decimal `Coupon` column. A coupon above 1
  raises `ValueError`.
- FRED quotes percent; the code divides by 100 where it reads Treasury yields.
- Time is in **years**, fractional allowed (4.5 is fine). Maturity can also be a date
  (`"YYYY-MM-DD"`, `date`, `datetime`, `Timestamp`).

Pricing
- `face` is the first argument of the pricing and DV01 functions and defaults to 100.
  It will become the real position size.
- Default coupon frequency and yield compounding are **semiannual** (`freq=2`,
  `compounding=2`), as US Treasuries pay. `compounding` must be a positive number
  (1 annual, 2 semiannual, 4 quarterly, 12 monthly); continuous compounding is not
  supported.
- Coupon dates count back from maturity in 1/freq-year steps, so the first period
  can be short.
- Currently uses **dirty** pricing in `bond_price()` and `present_value()`(accrued interest is not removed).
  A payment due on the valuation date counts as already paid, so the dirty price drops by the
  coupon that day; `src/sim/engine.py` books the coupon cash on that day to offset it.
- `Bond(issuer, coupon, maturity, face=100, freq=2, cusip=None, rating=None)`: the issuer
  comes first and the constructor validates its inputs. `bond.name` gives a label such as
  `"Example Corp 4.5% 2032"`.
- `cash_flows()` returns columns `t` (years to each payment) and `cash_flow`.
- `years_between()` is close to actual/actual. The day count is not final.

Errors
- Bad input raises `ValueError`; FRED failures raise `FredError`.

Data and secrets
- API keys live only in `.env`.
- `*.csv` is git-ignored

Brian: https://github.com/bbrianb/Bond-Hedge-Project
