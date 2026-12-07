# Scripts

Run any script from the repo root (or from anywhere) with `python scripts/<folder>/<name>.py`.
Charts and CSVs go to `outputs/<folder>/<script name>/`. Downloaded market data is cached in `data/raw/`.
Scripts that read FRED need `FRED_API_KEY` in the repo root `.env`.

Example: `python scripts/sims/run_sim.py`

## sims/ (hedge simulations)

- `run_sim.py`: hedges one made-up bond with 5-year Treasury futures (ZF) and compares hedged and unhedged P&L. Prices the bond off the Treasury curve at its remaining maturity (`CURVE_SERIES`; set it to None to price off DGS5). Writes `outputs/sims/run_sim/`.
- `example_sim.py`: hedges a made-up portfolio of bonds (edit the settings block) with ZF futures on synthetic data. No downloads, no API key. Writes `outputs/sims/example_sim/`.
- `1msimulation.py`: Brian's original hedge sim for one corporate bond, kept for reference. It is superseded by `run_sim.py`: it books the futures roll gaps as hedge P&L and includes roll days in the DV01 regression. Writes `outputs/sims/1msimulation/`.
- `finance_findings.py`: re-runs the Finance team's AT&T 4.35% 2029 ZN-hedged backtest (2022, Jan-Jun 2020, March 2020) with a BAA10Y-based spread proxy, and checks their Fed, yield, VIX, IG spread and default-odds findings against FRED. The team's anchor numbers come from a git-ignored JSON file; without it the script uses made-up placeholders and prints one line. Writes `outputs/sims/finance_findings/`.
- `finance_findings_bloomberg.py`: re-runs the same backtest with AT&T's own Bloomberg yields and prices instead of the proxy, and compares the two sources. Needs a licensed Bloomberg CSV (see `docs/bloomberg_data.md`). Without the CSV it prints one line and runs the proxy only. Writes `outputs/sims/finance_findings_bloomberg/`, which must never be committed or pushed.

## plots/ (charts from FRED and Yahoo data)

- `spreads.py`: plots US corporate option-adjusted spreads by rating from FRED. Writes `outputs/plots/spreads/`.
- `yield_curve.py`: plots the latest Treasury yield curve from FRED on a log maturity axis. Writes `outputs/plots/yield_curve/` (`yield-curve.png`).
- `t_rates.py`: 5Y and 10Y Treasury yields and SOFR, with the 10Y-5Y spread. Percent-format script. Writes `outputs/plots/t_rates/`: `treasury_sofr.csv`, `treasury_sofr_levels.png`, `treasury_sofr_slope.png` and `treasury_sofr_overlay.png`.

## data/ (Bloomberg data helpers)

Licensed data: never commit the exports, the formatted CSV or the share pack. See `docs/bloomberg_data.md`.

- `format_bloomberg_export.py <export.csv> [<out.csv>]`: turns a CSV saved from the Bloomberg Excel add-in into the CSV the Bloomberg sim reads, then checks it. Default output is `data/processed/att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv`. Exits with code 1 and a message if the export is not valid.
- `make_bloomberg_share.py [--pulled-by NAME] [--pulled-on yyyy-mm-dd]`: builds the team pack in `share/` (git-ignored): a folder and a zip with a README, an Excel workbook (About, Daily data, Fields and, if the team numbers file exists, Team anchors sheets), a CSV of the daily data, and a `machine/` folder with the files the scripts read. Needs the formatted CSV above; exits with code 1 if it is missing.

## reference/ (not used by the package)

- `bond_alternate.py`: Brian's alternate Bond class (`BondAlternate`), kept as a reference copy. Nothing imports it.

## tests/ (small examples and checks)

These are demo scripts, not the unit tests. The unit tests are in `tests/` at the repo root (`python -m pytest tests -q`).

- `bonds_live_demo.py`: price-yield relationship with live FRED market inputs, read from FRED's public fredgraph CSV (no API key). Falls back to hard-coded levels if that fails. Percent-format script. Writes `outputs/tests/bonds_live_demo/`.
- `ytm_test.py`: checks cash_flows, present_value and ytm on a 3-year 5% bond. Prints only.
- `zn.py`: downloads the full history of the 10-year Treasury futures (ZN=F) from Yahoo (`period="max"`). Prints only.
