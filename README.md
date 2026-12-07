# Lehigh-Bond-Portfolio
Lehigh Quant Club bond portfolio project 2026

Hedging the interest-rate risk of a 2x-levered investment-grade corporate bond
portfolio with CME 5-year (ZF) and 10-year (ZN) Treasury futures, and measuring the
fund's net yield after costs.

## Setup

Requires Python 3.10 to 3.13 (`requires-python = ">=3.10,<3.14"` in `pyproject.toml`).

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

## Tests

```
pip install -r requirements-dev.txt     # pytest, on top of requirements.txt
python -m pytest tests -q
```

The tests use made-up numbers and make no network calls.

## Bloomberg data (not shared)

`scripts/sims/finance_findings_bloomberg.py` can use Bloomberg prices and yields for one bond. The data is
licensed, so it is not in this repository. Never commit or push it, or any output made from it (CSVs and
PNGs in `outputs/sims/finance_findings_bloomberg/`).

To pull and format the data, see `docs/bloomberg_data.md`. Without the file, the script prints one line and
uses the BAA10Y proxy spread instead, so it still runs.

`scripts/data/make_bloomberg_share.py` builds a read-friendly pack (Excel, CSV, README and the two machine
files) in `share/`, which is git-ignored. It is for sharing inside the project team only.

The Finance team's anchor numbers are read by `sim.backtest.load_team_numbers()` from a git-ignored JSON
file in `data/processed/`. If that file is missing, the function returns made-up placeholder periods and
anchors, and the script prints one line saying there is no team comparison.

## File structure

```
src/                     installable packages (pip install -e .)
  bonds/
    bond.py              Bond class (one position: value, ytm, dv01, accrued_interest, clean_price) and bond_from_row()
    accrual.py           accrued_interest(): US 30/360 accrued interest on the real coupon schedule
    portfolio.py         Portfolio: a list of Bond; add_table(), get_value(), get_dv01()
    valuation.py         cash_flows(), bond_price(), present_value(), ytm(), sharpe_ratio()
    risk.py              modified_duration(), dv01() (reprice), dv01_linear() (duration approx.)
    tenor.py             years_between(), years_to_maturity()
    data.py              load_bonds(): read the bond table CSV
    credit.py            implied_default_probability(): default odds implied by a credit spread
  fred/
    fred_api.py          FRED helper: get_series(), get_latest(), get_dataset(), clean_dataset(), ...
  rates/
    treasury_curve.py    treasury_curve(), treasury_yield(), spread(), interp_yield()
  sim/                   hedge simulation library (used by the scripts in scripts/sims/)
    market.py            load_market_data(): Treasury yield, spreads, T-bill rate, futures prices and
                         (optional) the Treasury curve, cached in data/raw/
    curve.py             CURVE_TENORS, DEFAULT_CURVE (3M to 30Y FRED series), curve_yield(): Treasury
                         yield at any maturity by linear interpolation
    futures.py           FuturesContract, ZF and ZN, find_roll_dates(), futures_dv01(), contracts_to_short()
    portfolio.py         Position (bond + spread series), SimPortfolio, portfolio_from_table()
    engine.py            HedgeConfig, HedgeSimulation.run(start=None): daily hedged vs unhedged P&L
                         (start: earlier rows only feed the futures DV01 estimate; rolls cost trades);
                         with curve_series set, each bond is priced at the curve yield at its remaining
                         maturity plus its spread; optional leverage, financing and yield_beta
    report.py            stats_table(), pnl_sources(), hedge_effectiveness(), summarize()
    backtest.py          run_period(), anchored_spread(), backtest_table(), compare_sources(),
                         load_team_numbers(): backtests of one bond on any spread source and their tables
    bloomberg.py         load_bond_data() (checks the Bloomberg CSV), resolve_spread_source(), align_to_market(),
                         curve_spread(), accrued_interest(), clean_price(), price_check(), credit_compare(),
                         format_bloomberg_export()
scripts/                 runnable scripts (see scripts/README.md)
  sims/                  hedge simulations (run_sim.py, example_sim.py, 1msimulation.py, finance_findings*.py)
  data/                  Bloomberg data helpers (format_bloomberg_export.py, make_bloomberg_share.py)
  plots/                 spreads.py, yield_curve.py, t_rates.py
  tests/                 bonds_live_demo.py, ytm_test.py, zn.py (small checks, not the unit tests)
  reference/             bond_alternate.py: an alternate Bond class kept for reference; the package does not use it
tests/                   unit tests (python -m pytest tests -q)
outputs/<folder>/<script name>/   charts and CSVs each script writes
docs/                    how-to notes, such as docs/bloomberg_data.md (pulling and formatting Bloomberg data)
pyproject.toml           package config (setuptools, src layout)
requirements.txt         pinned runtime dependencies
requirements-dev.txt     pinned test dependencies (pytest)
.env.example             template for .env
```

Import from the package names, which re-export the main functions in each `__init__.py`:

```
from bonds import Bond, bond_price, cash_flows, load_bonds
from fred import get_series, FredError
from rates import treasury_curve, treasury_yield
from sim import HedgeConfig, HedgeSimulation, ZF, ZN
```

The names `ytm`, `modified_duration` and `dv01` exist both as functions in `bonds` (take numbers) and as
methods of `Bond` (take the bond). Do not add `sys.path` hacks or `from src. ...` imports.

## Conventions

Units
- Coupons, yields and spreads are **decimals**: 0.05 means 5%. `load_bonds()` turns
  the table's `Coupon (%)` column into a decimal `Coupon` column; it accepts numbers or text such as
  "4.375%", and raises `ValueError` for a blank or non-numeric coupon. `Bond` and `cash_flows()`
  reject a coupon outside [0, 1].
- FRED quotes percent; the code divides by 100 where it reads Treasury yields.
- Time is in **years**, fractional allowed (4.5 is fine). Maturity can also be a date
  (`"YYYY-MM-DD"`, `date`, `datetime`, `Timestamp`). `load_bonds()` reads `Maturity Date` only as ISO
  `YYYY-MM-DD`.

Pricing
- `face` defaults to 100, but its position varies: `bond_price(face_value, ...)` and
  `dv01(face, ...)` / `dv01_linear(face, ...)` take it first; `cash_flows(coupon, maturity, face=...)`,
  `ytm(price, coupon, years, face=...)` and `Bond(issuer, coupon, maturity, face=...)` take it after the
  maturity or years, as a keyword. `face` must be a finite number of 0 or more.
- Default coupon frequency and yield compounding are **semiannual** (`freq=2`,
  `compounding=2`), as US Treasuries pay. `freq` must be 1, 2, 4 or 12. `compounding` must be a positive
  number (1 annual, 2 semiannual, 4 quarterly, 12 monthly); continuous compounding is not
  supported.
- Coupon dates: with a numeric maturity, they count back from maturity in 1/freq-year steps, so the first
  period can be short. With a date maturity, they are the real calendar dates, maturity minus k months,
  each counted from maturity (end-of-month safe). An end-of-month maturity gets end-of-month coupon dates,
  each clipped to the month's last day. `Bond.dv01()` and `Bond.modified_duration()` use these
  dated cash flows for a date maturity.
- `bond_price()`, `present_value()` and `Bond.value()` return the **dirty** price (accrued interest is not
  removed). Every payment, including the final one, counts as paid on its date, so the dirty price drops
  by it that day; `src/sim/engine.py` books the coupon cash on that day to offset it. On the maturity
  date the value and the accrued interest are both 0.
- `Bond.accrued_interest(today)` is US 30/360 on the real coupon schedule, in units of `face`, and
  `Bond.clean_price(rate, today)` is the dirty value minus that accrued interest. US 30/360 accrual uses
  360/freq days per period (180 for semiannual). `ytm()` takes a dirty
  price in units of `face` (for `face=100_000`, pass about 98,500, not 98.5); the price must be between
  0.2 and 2.0 times `face`.
- `Bond(issuer, coupon, maturity, face=100, freq=2, cusip=None, rating=None)`: the issuer
  comes first and the constructor validates its inputs. A date maturity is stored as a `datetime.date`.
  `bond.name` gives a label such as `"Example Corp 4.5% 2032"`.
- `cash_flows()` returns columns `t` (years to each payment) and `cash_flow`.
- `sharpe_ratio()` returns NaN when the standard deviation is 0.
- `years_between()` is close to actual/actual. The day count is not final.

Errors
- Bad input raises `ValueError` (for example a bool or non-integer `freq`, a NaN maturity, or a NaN
  price in `ytm()`). FRED failures raise `FredError`: requests are retried 3 times on 429 and 5xx
  replies, and error messages never show the API key.
- The simulation checks its inputs too: `HedgeConfig` and `HedgeSimulation` raise `ValueError` for a
  bad setting, unsorted or duplicate market dates, or a NaN in a required column. The message names the
  column and the first bad date.

Hedge simulation
- `HedgeConfig.leverage` is `None` (unlevered, the default) or a number of 1 or more. With leverage, NAV
  is the bond value on the first reported day divided by `leverage`, and the rest is a fixed loan. Each
  day the loan costs `(rate + financing_spread)` times the years since the previous day, with the
  previous day's rate from the `financing_series` column (default `rf`, the 3-month Treasury). The
  financing cost comes off both the unhedged and the hedged P&L. It stops at the close-out date, once
  every bond has matured. The report then adds NAV, financing, and the return on NAV.
- `HedgeConfig.yield_beta=True` (with `curve_series` set) sizes the hedge on each position's DV01 times
  a rolling beta, the regression of its curve yield change on the `tsy` change over `dv01_window` days.
  The default assumes a 1:1 move (beta 1). The `hedge_dv01` column always holds the DV01 the hedge is
  sized on.
- A roll day that is also a rebalance day is charged as one close and one open of the new short. A roll
  without a rebalance is charged as a close and a reopen.

Data and secrets
- API keys live only in `.env`.
- `*.csv` is git-ignored

Brian: https://github.com/bbrianb/Bond-Hedge-Project
