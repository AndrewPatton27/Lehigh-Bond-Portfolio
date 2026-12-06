# Scripts

Run any script from the repo root (or from anywhere) with `python scripts/<folder>/<name>.py`.
Charts and CSVs go to `outputs/<folder>/<script name>/`. Downloaded market data is cached in `data/raw/`.
Scripts that read FRED need `FRED_API_KEY` in the repo root `.env`.

Example: `python scripts/sims/run_sim.py`

## sims/ (hedge simulations)

- `run_sim.py`: hedges one made-up bond with 5-year Treasury futures (ZF) and compares hedged and unhedged P&L. Writes `outputs/sims/run_sim/`.
- `example_sim.py`: hedges a made-up portfolio of bonds (edit the settings block) with ZF futures on synthetic data. No downloads, no API key. Writes `outputs/sims/example_sim/`.
- `1msimulation.py`: compares hedged and unhedged historical results for one corporate bond. Writes `outputs/sims/1msimulation/`.
- `finance_findings.py`: re-runs the Finance team's AT&T 4.35% 2029 ZN-hedged backtest (2022, Jan-Jun 2020, March 2020) with a BAA10Y-based spread proxy, and checks their Fed, yield, VIX, IG spread and default-odds findings against FRED. Writes `outputs/sims/finance_findings/`.

## plots/ (charts from FRED and Yahoo data)

- `spreads.py`: plots US corporate option-adjusted spreads by rating from FRED. Writes `outputs/plots/spreads/`.
- `yield-curve.py`: plots the latest Treasury yield curve from FRED. Writes `outputs/plots/yield-curve/`.
- `t_rates.py`: 5Y and 10Y Treasury yields and SOFR, with the 10Y-5Y spread. Percent-format script. Writes `outputs/plots/t_rates/` (CSV and PNGs).

## tests/ (small examples and checks)

- `bonds_live_demo.py`: price-yield relationship with live FRED market inputs. Percent-format script. Writes `outputs/tests/bonds_live_demo/`.
- `ytm_test.py`: checks cash_flows, present_value and ytm on a 3-year 5% bond. Prints only.
- `zn.py`: downloads the 10-year Treasury futures (ZN=F) price history from Yahoo. Prints only.
