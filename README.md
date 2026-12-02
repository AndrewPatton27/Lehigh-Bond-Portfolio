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
python scripts/spreads.py
```

Scripts save their output to `outputs/<script name>/`.

## Workflow

Nobody commits straight to `main`. Each change goes on its own branch and is merged
through a pull request, so two people editing the same file meet in the pull request,
not in a failed push.

Start a change from an up-to-date `main`:

```
git switch main
git pull
git switch -c <your-name>/<short-topic>
```

Commit as you go, then push the branch and open a pull request:

```
git push -u origin <your-name>/<short-topic>
gh pr create --fill
```

Before you push, run the tests and bring in other people's work:

```
python -m pytest scripts -q
git fetch
git merge origin/main
```

If the merge reports a conflict, open each file Git lists, keep the right parts of
both sides, delete the `<<<<<<<`, `=======` and `>>>>>>>` lines, then:

```
git add <file>
git commit
```

To lower the chance of conflicts:
- Keep pull requests small and merge them soon.
- Talk before renaming a shared function (for example in `src/bonds/valuation.py`);
  a rename breaks every script that imports it.
- Put a new experiment in a new file instead of editing someone else's script.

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
  fred/
    fred_api.py          FRED helper: get_series(), get_latest(), get_dataset(), clean_dataset(), ...
  rates/
    treasury_curve.py    treasury_curve(), treasury_yield(), spread()
scripts/                 runnable analysis scripts
  spreads.py             corporate OAS by rating
  yield-curve.py         latest Treasury yield curve
  t_rates.py             5Y/10Y Treasury yields and SOFR (percent-format, "# %%" cells)
  bonds_live_demo.py     price vs yield demo (percent-format)
  1msimulation.py        hedged vs unhedged historical results for one bond
  synthetic_hedge_simulation.py  four-year bond and futures hedge on synthetic data
  zn.py                  download ZN=F futures prices (yfinance)
  ytm_test.py            quick ytm() round-trip check
  sim.py                 hedges one corporate bond with ZN futures; hedged vs unhedged P&L
                         (needs yfinance; caches market data in data/raw/)
outputs/<script name>/   charts and CSVs each script writes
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
  coupon that day; `scripts/sim.py` books the coupon cash on that day to offset it.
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