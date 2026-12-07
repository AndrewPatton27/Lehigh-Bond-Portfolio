# All numbers below are made up; no Bloomberg data.
"""Tests for scripts/sims/finance_findings_bloomberg.py: the Bloomberg version of the AT&T backtest and its fallback.

All data is synthetic: load_market_data() is replaced by a made-up market, and the Bloomberg CSV is written to
tmp_path with made-up yields and spreads. Charts use Agg, and plt.show is patched.
"""

import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; must be set before the script imports pyplot

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import sim.backtest as sim_backtest
from bonds.bond import Bond
from bonds.tenor import years_to_maturity
from sim import DEFAULT_CURVE
from sim.backtest import PLACEHOLDER_PERIODS
from sim.bloomberg import expected_columns
from sim.curve import CURVE_TENORS, curve_columns, curve_yield

ROOT = Path(__file__).resolve().parents[1]
MADE_UP_SPREAD = 0.01  # made-up: the Bloomberg-style spread used to build the synthetic yields
MADE_UP_ZSPREAD = 0.015
MADE_UP_CDS = 0.005


# Made-up team numbers. The anchor spreads and reported values are not the Finance team's.
MADE_UP_TEAM = {
    "description": "made-up test numbers",
    "periods": {
        "2022": {"start": "2022-01-03", "end": "2022-12-30", "anchor_date": "2022-01-03", "anchor_spread": 0.0200},
        "Jan-Jun 2020": {"start": "2020-01-02", "end": "2020-06-30", "anchor_date": "2020-02-21", "anchor_spread": 0.0300},
        "March 2020": {"start": "2020-03-02", "end": "2020-03-31", "anchor_date": "2020-02-21", "anchor_spread": 0.0300},
    },
    "reported": {
        "2022": {"unhedged_return": -0.250, "hedged_return": 0.050, "variance_cut": 0.30,
                 "futures_offset": 0.80, "yield_variance_removed": 0.70},
        "Jan-Jun 2020": {"unhedged_return": 0.120, "hedged_return": -0.030, "variance_cut": 0.15,
                         "futures_offset": 1.05, "yield_variance_removed": 0.60},
        "March 2020": {"unhedged_return": -0.090, "hedged_return": -0.060, "variance_cut": 0.20,
                       "futures_offset": 1.00, "yield_variance_removed": 0.55},
    },
}


@pytest.fixture
def team_file(tmp_path):
    """A made-up team numbers JSON file in tmp_path."""
    path = tmp_path / "team_numbers.json"
    path.write_text(json.dumps(MADE_UP_TEAM), encoding="utf-8")
    return path


def load_script(team_file: Path):
    """Import scripts/sims/finance_findings_bloomberg.py with its team numbers read from `team_file`.

    The script calls sim.backtest.load_team_numbers at import time. That name is swapped for the
    duration of the import, so the test's file (or a missing path) is used and the real file never is.
    """
    real_loader = sim_backtest.load_team_numbers
    sim_backtest.load_team_numbers = lambda _path: real_loader(team_file)
    try:
        spec = importlib.util.spec_from_file_location(
            "finance_findings_bloomberg", ROOT / "scripts" / "sims" / "finance_findings_bloomberg.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sim_backtest.load_team_numbers = real_loader
    return module


def make_market(start="2019-09-03", end="2022-12-30", seed=0):
    """Synthetic market data like load_market_data() returns: tsy (10y), rf, fut (ZN), BAA10Y and the curve.

    The futures price moves -0.08 points per bp of tsy. All values are made up.
    """
    idx = pd.bdate_range(start, end)
    n = len(idx)
    rng = np.random.default_rng(seed)
    d_y = rng.normal(0, 0.0005, n)  # ~5 bp a day
    d_y[0] = 0
    tsy = 0.02 + np.cumsum(d_y)
    fut = 100 - np.cumsum(d_y) * 10_000 * 80 / 1_000
    baa = 0.01 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    data = {"tsy": tsy, "rf": 0.01, "fut": fut, "BAA10Y": baa}
    for sid, col in zip(DEFAULT_CURVE, curve_columns(DEFAULT_CURVE)):
        data[col] = tsy + 0.001 * CURVE_TENORS[sid]  # upward sloping curve
    market = pd.DataFrame(data, index=idx)
    market.attrs.update(treasury_series="DGS10", futures_ticker="ZN=F", rf_series="DGS3MO",
                        spread_series=["BAA10Y"], curve_series=list(DEFAULT_CURVE))
    return market


def days_360_us(start, end):
    """Day count on the US (NASD) 30/360 rule, written independently of the library (no end-of-February rule)."""
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def street_clean(coupon, maturity, y, day, face=100.0):
    """Street-convention clean price per 100 of face, from a yield.

    Semiannual coupons on dates maturity minus k * 6 months (counted from maturity, so no drift), 30/360 accrual,
    fractional first period w = (days to next coupon) / 180 discounted at y / 2 per period.
    Dirty = sum of coupons and principal discounted at (1 + y/2)^-(j + w); clean = dirty - accrued.
    """
    mat = pd.Timestamp(maturity)
    d = pd.Timestamp(day)
    k = 0
    while mat - pd.DateOffset(months=6 * (k + 1)) > d:  # walk back to the last coupon on or before d
        k += 1
    nxt = mat - pd.DateOffset(months=6 * k)
    prv = mat - pd.DateOffset(months=6 * (k + 1))
    n = k + 1  # coupons from nxt to maturity, inclusive
    period = days_360_us(prv, nxt)
    accrued_days = days_360_us(prv, d)
    w = (period - accrued_days) / period
    c = coupon * face / 2
    v = 1 / (1 + y / 2)
    dirty = sum(c * v ** (j + w) for j in range(n)) + face * v ** (n - 1 + w)
    return dirty - c * accrued_days / period


def write_bloomberg_csv(path, mod, market):
    """Write a made-up Bloomberg file in the internal layout for every market day from 2020-01-02 to 2022-12-30.

    The yield is the default curve at the bond's remaining maturity plus MADE_UP_SPREAD. PX_LAST is a street-convention
    clean price from that yield (street_clean, independent of the library's pricing), so the model should agree with
    it closely and no period should be flagged.
    """
    prefix = "att"
    dates = market.index[(market.index >= "2020-01-02") & (market.index <= "2022-12-30")]
    cols = curve_columns(mod.CURVE_SERIES)
    tenors = [CURVE_TENORS[s] for s in mod.CURVE_SERIES]
    rows = []
    for d in dates:
        treasury = curve_yield([market.at[d, c] for c in cols], tenors, years_to_maturity(mod.BOND.maturity, d))
        ytm = treasury + MADE_UP_SPREAD
        clean = street_clean(mod.BOND.coupon, mod.BOND.maturity, ytm, d)
        rows.append({"date": d.strftime("%Y-%m-%d"), f"{prefix}_px_bid": clean - 0.05,
                     f"{prefix}_px_ask": clean + 0.05, f"{prefix}_px_last": clean, f"{prefix}_ytm": ytm,
                     f"{prefix}_zspread": MADE_UP_ZSPREAD, f"{prefix}_cds_5y": MADE_UP_CDS})
    pd.DataFrame(rows, columns=expected_columns(prefix)).to_csv(path, index=False)
    return path


def read_out(out, name):
    """Read one CSV that the script wrote to the output folder."""
    return pd.read_csv(out / name, index_col=0)


def test_missing_file_falls_back_to_proxy(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    market = make_market()
    monkeypatch.setattr(mod, "load_market_data", lambda *a, **k: market)
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)
    missing = tmp_path / "missing.csv"

    mod.main(source="bloomberg", path=missing)
    plt.close("all")

    out = tmp_path / "out"
    printed = capsys.readouterr().out
    assert (f"Bloomberg file {missing} not found; using the proxy spread instead "
            "(see docs/bloomberg_data.md).") in printed
    comparison = read_out(out, "backtest_comparison.csv")
    assert set(comparison["spread_source"]) == {"proxy"}
    assert len(comparison) == 3
    assert not (out / "proxy_vs_bloomberg.csv").exists()


def test_bloomberg_run_writes_all_comparison_files(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    market = make_market()
    monkeypatch.setattr(mod, "load_market_data", lambda *a, **k: market)
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)
    csv_path = write_bloomberg_csv(tmp_path / "att.csv", mod, market)

    mod.main(source="bloomberg", path=csv_path)
    plt.close("all")

    out = tmp_path / "out"
    assert "licensed" in capsys.readouterr().out  # the notice that the outputs use licensed data
    for name in ("proxy_vs_bloomberg.csv", "price_check.csv", "credit_compare.csv", "backtest_comparison.csv"):
        assert (out / name).exists(), name

    comparison = read_out(out, "backtest_comparison.csv")
    assert set(comparison["spread_source"]) == {"proxy", "bloomberg"}
    bbg = comparison[comparison["spread_source"] == "bloomberg"]
    assert len(bbg) == 3
    # the start spread is the made-up spread in basis points, so 100 bp on the start day
    assert np.allclose(bbg["spread_start_bp"].to_numpy(), MADE_UP_SPREAD * 10_000, atol=1e-6)

    prices = read_out(out, "price_check.csv")
    assert not prices["flagged"].any()
    assert prices["max_abs_error"].max() < 0.05  # model vs independent street-convention price, points per 100

    credit = read_out(out, "credit_compare.csv")
    assert np.allclose(credit["basis"].to_numpy(), MADE_UP_ZSPREAD - MADE_UP_CDS)

    for slug in ("2022", "jan_jun_2020", "march_2020"):
        assert (out / slug / "sim_results.csv").exists()
        assert (out / slug / "pnl.png").exists()


def test_proxy_source_ignores_an_existing_file(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    market = make_market()
    monkeypatch.setattr(mod, "load_market_data", lambda *a, **k: market)
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)
    csv_path = write_bloomberg_csv(tmp_path / "att.csv", mod, market)

    mod.main(source="proxy", path=csv_path)
    plt.close("all")

    out = tmp_path / "out"
    comparison = read_out(out, "backtest_comparison.csv")
    assert set(comparison["spread_source"]) == {"proxy"}
    assert not (out / "proxy_vs_bloomberg.csv").exists()
    assert "licensed" not in capsys.readouterr().out


def test_settings_point_at_the_shared_team_file(tmp_path):
    mod = load_script(tmp_path / "missing.json")
    assert mod.TEAM_NUMBERS_FILE == ROOT / "data" / "processed" / "finance_team_bloomberg_anchors.json"
    assert mod.BLOOMBERG_CSV.name == "att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv"


def test_periods_are_loaded_not_copied(team_file):
    mod = load_script(team_file)
    assert mod.PLACEHOLDER is False
    assert mod.PERIODS["2022"] == ("2022-01-03", "2022-12-30", "2022-01-03", 0.0200)
    assert mod.REPORTED["March 2020"]["hedged_return"] == pytest.approx(-0.060)


def test_missing_team_file_uses_placeholders(tmp_path):
    mod = load_script(tmp_path / "missing.json")
    assert mod.PLACEHOLDER is True
    assert set(mod.PERIODS) == set(PLACEHOLDER_PERIODS)
    assert mod.REPORTED == {}


def test_placeholder_run_prints_one_notice(tmp_path, monkeypatch, capsys):
    mod = load_script(tmp_path / "missing.json")
    monkeypatch.setattr(mod, "load_market_data", lambda *a, **k: make_market())
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)

    mod.main(source="proxy", path=tmp_path / "missing.csv")
    plt.close("all")

    assert "team numbers file not found: using made-up anchors, no team comparison" in capsys.readouterr().out
    comparison = read_out(tmp_path / "out", "backtest_comparison.csv")
    assert not any(col.endswith("_team") for col in comparison.columns)
