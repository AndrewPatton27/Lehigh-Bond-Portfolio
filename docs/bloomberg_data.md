# Bloomberg bond data for `finance_findings_bloomberg.py`

`scripts/sims/finance_findings_bloomberg.py` re-runs the Finance team's AT&T 4.35% 2029 hedge backtest with
AT&T's own Bloomberg prices and yields. The default `scripts/sims/finance_findings.py` uses a spread built from
FRED's BAA10Y instead. The Bloomberg data is **not in this repository** and is never shared through it, so
anyone who wants to run the Bloomberg version has to pull the data themselves. This page explains how.

Without the file, the script prints one line and runs with the BAA10Y proxy, so it works for everyone.

## Licence: do not push this data

Bloomberg Terminal data is licensed to the person or institution that pulls it. Redistribution is not
allowed.

- **Never commit or push** the Bloomberg CSV, the Excel export, or anything made from them. This covers every
  file the script writes to `outputs/sims/finance_findings_bloomberg/` (CSVs and PNGs).
- **Do not put real Bloomberg values in code, tests, comments or docs.** Tests use made-up numbers only.
- Before you share results with anyone outside the team (a paper, a slide, a chat), check what your terminal's
  licence allows. Ask the person who runs the terminal, for example a university finance lab.

How the repo protects the data:

The tracked `.gitignore` covers all of the following, so nothing here is staged by default:

- `data/**/*bloomberg*`: the engine-format CSV, the team numbers JSON (`finance_team_bloomberg_anchors.json`)
  and any raw export with `bloomberg` in its name.
- `outputs/sims/finance_findings_bloomberg/`: every CSV and PNG the Bloomberg script writes.
- `share/`: the team data pack and its zip (see "Sharing the data with the team").
- `*.xlsx` and `*.zip`: the Excel export and any archive. Also `*.csv` in general.

You no longer need the old `.git/info/exclude` lines. They are harmless if you keep them as an extra guard, but
the tracked `.gitignore` is the real protection. Ignored files can still be added with `git add -f`, so do not
force-add them.

Before every push, run `git status`. Check that no Bloomberg file, no `share/` file and nothing under
`outputs/sims/finance_findings_bloomberg/` is listed.

## Sharing the data with the team

The team can share the Bloomberg data inside the Lehigh Mountain Quants project team. It must never go to
GitHub or any public place. Build one pack and send that single zip.

Build it from the repo root, after the engine-format CSV exists (run the converter first if it does not):

```
python scripts/data/make_bloomberg_share.py --pulled-by "Your name" --pulled-on 2026-12-07
```

Both options are optional. Without them the README says "not recorded". The script checks the CSV with the same
rules as the sims. A missing or bad CSV prints a message and exits with code 1, and nothing is written.

The script writes two things to `share/`:

- `share/att_4p35_2029_bloomberg_<start>_<end>/`, the pack folder, containing:
  - `README.txt`: what the data is, who pulled it and when, the field table, how to use it, and the licence note.
  - `att_4p35_2029_daily.xlsx`: sheets `About`, `Daily data` (prices per 100, yield in %, spreads in bp), `Fields`
    and `Team anchors`.
  - `att_4p35_2029_daily.csv`: the same table as the `Daily data` sheet.
  - `machine/`: exact copies of the engine-format CSV and, if it exists, the team numbers JSON. These are the
    files the scripts read.
- `share/att_4p35_2029_bloomberg_<start>_<end>.zip`: the whole folder, ready to send.

The `Team anchors` sheet and the JSON copy are only in the pack when `data/processed/finance_team_bloomberg_anchors.json`
exists. That JSON holds the anchor spreads for each backtest period and the Finance team's reported results.
It is team-licensed data too, so it is covered by the same rules.

Recipients:

1. Unzip the pack.
2. Copy the files in `machine/` into `data/processed/`, keeping the file names.
3. From the repo root, run `python scripts/sims/finance_findings_bloomberg.py`.

Rules for the pack:

- Send the zip only to people on the project team. Check first that your own terminal licence allows it.
- Do not post it publicly, attach it to a public issue, or upload it to GitHub.
- Do not commit `share/`, the zip, the xlsx or the machine files. They are git-ignored; keep it that way.

## What to pull

| Item | Value |
|---|---|
| Bond | AT&T Inc 4.35% senior notes due 2029-03-01, CUSIP `00206RHJ4` |
| Pricing source | BGN (Bloomberg Generic composite). Security string: `00206RHJ4@BGN Corp` |
| Dates | 2020-01-02 to 2025-01-02, daily, trading days only |
| Bond fields | `PX_BID`, `PX_ASK`, `PX_LAST` (clean price per 100 face), `YLD_YTM_MID` (yield to maturity, in percent), `Z_SPRD_MID` (Z-spread, in bp) |
| CDS | AT&T 5-year senior USD CDS, field `PX_LAST` (quoted in bp) |

Things to check on the terminal (not verified here):

- **CDS ticker.** Find AT&T's 5-year senior CDS ticker on the terminal, for example by searching "AT&T CDS" or
  using the issuer's CDS page. Write down the ticker you used.
- **Units.** Use `FLDS` on the terminal to confirm that `YLD_YTM_MID` is in percent and that `Z_SPRD_MID` and
  the CDS quote are in bp. The converter divides by 100, 10,000 and 10,000.
- **`PX_LAST` under BGN.** For a bond priced under BGN, `PX_LAST` is the composite price. Note whether your
  terminal shows a mid or a bid price.

## How to pull it (Excel add-in)

1. On a Bloomberg Terminal PC, open Excel with the Bloomberg add-in.
2. Write these headers in row 1, columns A to G:
   `date, PX_BID, PX_ASK, PX_LAST, YLD_YTM_MID, Z_SPRD_MID, CDS_5Y`.
3. In A2, pull the bond. Set `Fill=B` so that days with no price stay blank. **Do not use the default fill:
   it copies the last value forward, and the sim must not forward-fill.**
   ```
   =BDH("00206RHJ4@BGN Corp","PX_BID,PX_ASK,PX_LAST,YLD_YTM_MID,Z_SPRD_MID","2020-01-02","2025-01-02","Days=W","Fill=B")
   ```
   This writes the dates in column A and the five fields in columns B to F.
4. In a free column, for example I2, pull the CDS with the same date settings. Put your CDS ticker in place of
   `<CDS ticker>`:
   ```
   =BDH("<CDS ticker>","PX_LAST","2020-01-02","2025-01-02","Days=W","Fill=B")
   ```
   Check that its dates line up row for row with column A. With `Days=W` both formulas list every weekday.
   Copy the CDS values (not the dates) into column G.
5. Paste all the values in place as values, not formulas. Delete the helper columns.
6. Format column A as `yyyy-mm-dd` (Format Cells, Custom). If you skip this, Excel saves dates in your local
   format. A day-first locale such as `02/01/2020` would then be read month-first and silently swap day and
   month. Dates left as plain numbers (Excel serial days) are also accepted.
7. Save the sheet as CSV, for example `att_bloomberg_export.csv`. Keep the CSV and the Excel workbook outside
   the repo, or give them a name containing `bloomberg` under `data/raw/` or `data/processed/` so git
   ignores them. An `.xlsx` with another name inside the repo is **not** ignored.

Blank days often show as the text `#N/A N/A`, not as empty cells. That is fine: the converter treats any cell
starting with `#N/A`, and any empty cell, as missing.

Python alternative: on a terminal PC with the Bloomberg API (`blpapi`), a wrapper such as `xbbg`
(`blp.bdh(...)`) can pull the same fields and dates. The resulting table must have the same seven columns.

## How to format it

Run the converter from the repo root:

```
python scripts/data/format_bloomberg_export.py att_bloomberg_export.csv
```

A second argument sets another output path. The converter does the following:

- Reads the header names `date, PX_BID, PX_ASK, PX_LAST, YLD_YTM_MID, Z_SPRD_MID, CDS_5Y`. It stops with an
  error if any of them is missing.
- Reads `date` as text dates, or as Excel serial day numbers (days since 1899-12-30) if the column is numeric.
- Treats empty cells and any cell starting with `#N/A` as missing. Any other text in a number column, such as
  `5,00` (a made-up example), is an error that names the column and the value.
- Divides `YLD_YTM_MID` by 100 and `Z_SPRD_MID` and the CDS by 10,000, so all of them become decimals.
- Renames the columns and sorts by date.
- Drops fully blank rows (Excel can add some at the end).
- Drops rows where `PX_LAST` and `YLD_YTM_MID` are both blank, and prints how many. These are days the bond
  market was closed, such as holidays, including days like Columbus Day and Veterans Day when the CDS may
  still have a quote.
- Writes a temporary file `<output>.tmp.csv` and validates it. Only a valid file replaces
  `data/processed/att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv`. On a bad export it prints
  `Export not valid: ...`, exits with code 1, and does not touch the existing output file (on a first run, no output file is written). A
  missing export file, or an output file held open in Excel, prints `Export failed: ...` and exits with code 1.

The finished CSV has exactly these columns:

| Column | Meaning | Units |
|---|---|---|
| `date` | trading day, `yyyy-mm-dd`, ascending, no repeats | |
| `att_px_bid`, `att_px_ask`, `att_px_last` | clean prices | per 100 face |
| `att_ytm` | yield to maturity | decimal (an example yield of 5.00% is 0.0500; made-up number) |
| `att_zspread` | Bloomberg Z-spread | decimal |
| `att_cds_5y` | 5-year CDS spread | decimal |

The validation enforces these rules:

- `att_px_last`, `att_ytm`, `att_zspread` and `att_cds_5y` have no blanks. Bid and ask may be blank.
- The file covers every backtest period: 2022, Jan-Jun 2020 and March 2020.

If the validation finds a blank in a used field, for example a day with a bond price but no CDS quote, it
fails and names the day. Fix the export, or delete that row. **Do not fill it in.** Days with no bond price
at all are already dropped by the converter (see above).

## Run

```
python scripts/sims/finance_findings_bloomberg.py
```

The script makes the following changes to the data:

- It keeps only the days that are in both FRED and Yahoo, and prints how many Bloomberg days were dropped.
- It computes the spread the engine needs: AT&T's yield minus the FRED Treasury curve at the bond's
  remaining maturity. It does not use the Z-spread, because the Z-spread is measured against a different
  curve.
- It compares the model's clean price with `PX_LAST` and flags large differences. Typical causes are day
  count (30/360 vs actual), accrued interest, and settlement date. The model's clean price is its dirty
  price minus 30/360 accrued interest over the engine's own coupon period. The engine counts coupon dates
  back from maturity in actual/actual half-years, so it can book a coupon up to a day early (for this bond,
  the Sep 1 coupon on Aug 31).

- The Z-spread and the CDS are only compared with the engine spread (`credit_compare.csv`, basis = Z-spread
  minus CDS). They never enter the hedge simulation.
- It always runs the BAA10Y proxy as well, so the two sources can be compared.

All outputs go to `outputs/sims/finance_findings_bloomberg/`. **Do not commit or push them.**

| File | What it holds |
|---|---|
| `backtest_comparison.csv` | each period's results next to the team's reported numbers, one row per source and period (`spread_source`) |
| `proxy_vs_bloomberg.csv` | each metric under the proxy and under Bloomberg, the team's value and the change; `changes_most` marks the period whose hedged return moves most |
| `price_check.csv` | model clean price vs `PX_LAST`: days compared, mean and max absolute error (points per 100), date of the max, flag (over 0.25 points) |
| `credit_compare.csv` | engine spread, Z-spread, CDS and basis by day |
| `<period>/` | `sim_results.csv`, `pnl.png`, `pnl_breakdown.png` for the source used |

## Optional: futures data (not used yet)

The sims take Treasury futures prices from Yahoo's continuous `ZN=F` and roll on fixed calendar dates. The
Finance team used Bloomberg's front and second 10-year contracts and rolled when the second contract's volume
passed the front month's. This is the most likely reason our 2020 futures offset is below theirs. To match
them, pull `PX_LAST` and `VOLUME` for `TY1 Comdty` and `TY2 Comdty` from 2019-09-03 to 2022-12-30 (the extra
months give the 60-day DV01 regression its history). The code cannot read these yet: it would need a futures
loader and a volume-based roll rule in `src/sim/futures.py`. The same licence rules apply.
