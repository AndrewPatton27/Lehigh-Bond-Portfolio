"""Tests for scripts/sims/finance_findings.py: settings, the team numbers loader, the AT&T proxy spread, the backtest, the FRED checks and main().

All data is synthetic. The team numbers are a made-up JSON file in tmp_path (never the real file), load_market_data and
get_dataset are replaced, so no FRED or Yahoo calls are made.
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
from fred.fred_api import FredError
from sim import CURVE_TENORS, DEFAULT_CURVE
from sim.backtest import PLACEHOLDER_PERIODS
from sim.curve import curve_columns

ROOT = Path(__file__).resolve().parents[1]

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
    """Import scripts/sims/finance_findings.py with its team numbers read from `team_file`.

    The script calls sim.backtest.load_team_numbers at import time. That name is swapped for the
    duration of the import, so the test's file (or a missing path) is used and the real file never is.
    """
    real_loader = sim_backtest.load_team_numbers
    sim_backtest.load_team_numbers = lambda _path: real_loader(team_file)
    try:
        spec = importlib.util.spec_from_file_location("finance_findings", ROOT / "scripts" / "sims" / "finance_findings.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sim_backtest.load_team_numbers = real_loader
    return module


def make_market(start="2019-09-03", end="2022-12-30", seed=0):
    """Synthetic market data like load_market_data() returns: tsy (10y), rf, fut (ZN), BAA10Y and the curve.

    The futures price moves -0.08 points per bp of tsy, which is about $80 a bp per contract.
    """
    idx = pd.bdate_range(start, end)
    n = len(idx)
    rng = np.random.default_rng(seed)
    d_y = rng.normal(0, 0.0005, n)  # ~5 bp a day
    d_y[0] = 0
    tsy = 0.03 + np.cumsum(d_y)
    fut = 110 - np.cumsum(d_y) * 10_000 * 80 / 1_000
    baa = 0.02 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    data = {"tsy": tsy, "rf": 0.02, "fut": fut, "BAA10Y": baa}
    for sid, col in zip(DEFAULT_CURVE, curve_columns(DEFAULT_CURVE)):
        data[col] = tsy + 0.001 * CURVE_TENORS[sid]  # upward sloping curve
    market = pd.DataFrame(data, index=idx)
    market.attrs.update(treasury_series="DGS10", futures_ticker="ZN=F", rf_series="DGS3MO",
                        spread_series=["BAA10Y"], curve_series=list(DEFAULT_CURVE))
    return market


def make_fred(jumps_on_dates=(), missing=()):
    """Hand-built FRED frame for 2026 with flat levels, plus level shifts on the given dates.

    Args:
        jumps_on_dates: Pairs (date, dDGS5 in decimals, dDGS10 in decimals) applied as level shifts
            from that date on. The release-day change is the shift on that date.
        missing: Dates to drop from the frame, to test a missing day.

    Returns:
        A DataFrame with DGS5, DGS10, VIXCLS, BAMLC0A0CM, DFEDTARL and DFEDTARU on business days.
    """
    idx = pd.bdate_range("2026-01-01", "2026-12-05")
    frame = pd.DataFrame({
        "DGS5": 4.00, "DGS10": 4.20, "VIXCLS": 20.0, "BAMLC0A0CM": 1.00,
        "DFEDTARL": 3.75, "DFEDTARU": 4.00,
    }, index=idx, dtype=float)
    for date, d5, d10 in jumps_on_dates:
        frame.loc[frame.index >= pd.Timestamp(date), "DGS5"] += d5
        frame.loc[frame.index >= pd.Timestamp(date), "DGS10"] += d10
    frame.index.name = "date"
    return frame.drop([pd.Timestamp(d) for d in missing if pd.Timestamp(d) in frame.index])


def test_settings_match_finance_findings(team_file):
    mod = load_script(team_file)
    assert mod.BOND.name == "AT&T 4.35% 2029"
    assert mod.BOND.face == 10_000_000
    assert mod.BOND.cusip == "00206RHJ4"
    assert mod.BOND.rating == "BBB"
    assert mod.FUTURES.ticker == "ZN=F"
    assert mod.REBALANCE_EVERY == 21
    assert mod.COST_PER_CONTRACT == 9.0
    assert mod.CURVE_SERIES == DEFAULT_CURVE
    assert mod.CONFIG.curve_series == DEFAULT_CURVE
    assert mod.SPREAD_SERIES == "BAA10Y"
    assert mod.TEAM_NUMBERS_FILE == ROOT / "data" / "processed" / "finance_team_bloomberg_anchors.json"
    assert mod.PLACEHOLDER is False
    assert mod.PERIODS["2022"] == ("2022-01-03", "2022-12-30", "2022-01-03", 0.0200)
    assert mod.PERIODS["March 2020"][2:] == ("2020-02-21", 0.0300)
    assert list(mod.REPORTED) == list(mod.PERIODS)
    assert mod.DATA_START == "2019-09-03" and mod.DATA_END == "2022-12-30"
    assert mod.OUTPUT_DIR == ROOT / "outputs" / "sims" / "finance_findings"


def test_team_numbers_loaded_from_file_not_copied(team_file):
    mod = load_script(team_file)
    assert mod.REPORTED["2022"]["hedged_return"] == pytest.approx(0.050)
    assert set(mod.PERIODS) == set(MADE_UP_TEAM["periods"])


def test_missing_team_file_uses_placeholders(tmp_path):
    mod = load_script(tmp_path / "missing.json")
    assert mod.PLACEHOLDER is True
    assert set(mod.PERIODS) == set(PLACEHOLDER_PERIODS)
    assert mod.REPORTED == {}


def test_bad_team_file_raises_at_import(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_script(bad)


def test_proxy_spread_hits_anchor_and_keeps_baa_changes(team_file):
    mod = load_script(team_file)
    market = make_market()
    proxy = mod.anchored_spread(market["BAA10Y"], "2022-01-03", 0.0200, mod.PROXY_COLUMN)
    assert proxy.name == "ATT_PROXY"
    assert proxy.loc["2022-01-03"] == pytest.approx(0.0200)
    diff_proxy = proxy.diff().dropna()
    diff_baa = market["BAA10Y"].diff().dropna()
    np.testing.assert_allclose(diff_proxy.to_numpy(), diff_baa.to_numpy(), atol=1e-15)


def test_proxy_spread_before_data_raises(team_file):
    mod = load_script(team_file)
    with pytest.raises(ValueError, match="before the market data starts"):
        mod.anchored_spread(make_market()["BAA10Y"], "2019-01-02", 0.0300, mod.PROXY_COLUMN)


def test_run_period_is_hedged_from_the_period_start(team_file):
    mod = load_script(team_file)
    market = make_market()
    spread = mod.anchored_spread(market["BAA10Y"], "2020-02-21", 0.0300, mod.PROXY_COLUMN)
    start, end, _anchor, _level = mod.PERIODS["March 2020"]
    out = mod.run_period(market, mod.BOND, spread, start, end, mod.CONFIG, "proxy")
    assert out.index[0] >= pd.Timestamp("2020-03-02")
    assert out.index[-1] <= pd.Timestamp("2020-03-31")
    assert out["contracts_short"].iloc[0] != 0  # the hedge is on from the first day
    # the proxy moves with BAA10Y from the anchor (2020-02-21) to the period start (2020-03-02)
    baa = market["BAA10Y"]
    expected_start = 0.0300 + baa.asof(pd.Timestamp("2020-03-02")) - baa.asof(pd.Timestamp("2020-02-21"))
    assert out.attrs["spread_start"] == pytest.approx(expected_start)
    assert out.attrs["spread_source"] == "proxy"
    assert market.attrs["treasury_series"] == "DGS10"  # the caller's market is not changed


def test_backtest_table_has_a_row_per_period_and_team_columns(team_file):
    mod = load_script(team_file)
    market = make_market()
    results = {"proxy": {}}
    for name, (start, end, anchor, level) in mod.PERIODS.items():
        spread = mod.anchored_spread(market["BAA10Y"], anchor, level, mod.PROXY_COLUMN)
        results["proxy"][name] = mod.run_period(market, mod.BOND, spread, start, end, mod.CONFIG, "proxy")
    anchors = {name: period[2] for name, period in mod.PERIODS.items()}
    table = mod.backtest_table(results, mod.REPORTED, anchors)
    assert list(table.index) == list(mod.PERIODS)
    for name in mod.PERIODS:
        for metric, team_value in mod.REPORTED[name].items():
            assert table.loc[name, f"{metric}_team"] == team_value
            assert f"{metric}_ours" in table.columns
    assert {"carry", "yield_effect", "spread_effect", "futures_pnl", "cost", "contracts_at_start",
            "spread_start_bp", "spread_end_bp", "anchor_date", "spread_source"} <= set(table.columns)
    assert table.loc["2022", "spread_start_bp"] == pytest.approx(200.0)  # made-up 2.00% anchor on the start day
    assert table.loc["2022", "anchor_date"] == "2022-01-03"
    assert table.loc["March 2020", "anchor_date"] == "2020-02-21"
    assert set(table["spread_source"]) == {"proxy"}


def test_fred_checks_cpi_match_and_missing_date(tmp_path, monkeypatch, team_file):
    mod = load_script(team_file)
    monkeypatch.setattr(mod, "FRED_CACHE", tmp_path / "missing.csv")  # not cached, so get_dataset is called
    frame = make_fred(jumps_on_dates=[("2026-11-10", 0.14, 0.10)])
    monkeypatch.setattr(mod, "get_dataset", lambda series, start, end: frame)
    checks = mod.fred_checks().set_index("item")
    assert checks.loc["dDGS5, bp", "match"] == True  # noqa: E712
    assert checks.loc["dDGS5, bp", "our_value"] == pytest.approx(14)
    assert checks.loc["dDGS10, bp", "match"] == True  # noqa: E712
    assert checks.loc["dDGS10, bp", "our_value"] == pytest.approx(10)

    missing = make_fred(jumps_on_dates=[("2026-11-10", 0.14, 0.10)], missing=["2026-11-10"])
    monkeypatch.setattr(mod, "FRED_CACHE", tmp_path / "missing_day.csv")  # the first call cached the full frame
    monkeypatch.setattr(mod, "get_dataset", lambda series, start, end: missing)
    checks = mod.fred_checks().set_index("item")
    assert np.isnan(checks.loc["dDGS5, bp", "our_value"])
    assert checks.loc["dDGS5, bp", "match"] == False  # noqa: E712


def test_fred_checks_candidate_dates_and_cache(tmp_path, monkeypatch, team_file):
    mod = load_script(team_file)
    cache = tmp_path / "fred.csv"
    monkeypatch.setattr(mod, "FRED_CACHE", cache)
    frame = make_fred(jumps_on_dates=[("2026-10-15", 0.05, 0.02)])
    calls = []

    def fake_get(series, start, end):
        calls.append((tuple(series), start, end))
        return frame

    monkeypatch.setattr(mod, "get_dataset", fake_get)
    checks = mod.fred_checks().set_index("item")
    jobs = checks.loc["candidate dates with dDGS5 +5 / dDGS10 +2 bp"]
    assert jobs["our_value"] == "2026-10-15"
    assert jobs["match"] == True  # noqa: E712
    assert checks.loc["candidate dates with dDGS5 -7 / dDGS10 -7 bp", "match"] == False  # noqa: E712
    assert cache.exists()
    mod.fred_checks()  # second call reads the cache
    assert len(calls) == 1


def test_fred_checks_refresh_refetches_fresh_cache(tmp_path, monkeypatch, team_file):
    mod = load_script(team_file)
    cache = tmp_path / "fred.csv"
    monkeypatch.setattr(mod, "FRED_CACHE", cache)
    make_fred().to_csv(cache)  # fresh: DGS10 has a value on the expected last date
    calls = []

    def fake_get(series, start, end):
        calls.append((start, end))
        return make_fred()

    monkeypatch.setattr(mod, "get_dataset", fake_get)
    mod.fred_checks()  # fresh cache, no refetch
    assert calls == []
    mod.fred_checks(refresh=True)
    assert len(calls) == 1


def test_fred_checks_refetches_stale_cache(tmp_path, monkeypatch, team_file):
    mod = load_script(team_file)
    cache = tmp_path / "fred.csv"
    monkeypatch.setattr(mod, "FRED_CACHE", cache)
    stale = make_fred()
    stale.loc[pd.Timestamp("2026-12-04"), "DGS10"] = np.nan  # cached before FRED published 2026-12-04
    stale.to_csv(cache)
    calls = []

    def fake_get(series, start, end):
        calls.append((start, end))
        return make_fred()

    monkeypatch.setattr(mod, "get_dataset", fake_get)
    assert mod._expected_fred_end() == pd.Timestamp("2026-12-04")  # FRED_END 2026-12-05 is a Saturday
    mod.fred_checks()
    assert len(calls) == 1
    refreshed = pd.read_csv(cache, index_col=0, parse_dates=True)
    assert refreshed.loc[pd.Timestamp("2026-12-04"), "DGS10"] == pytest.approx(4.20)


def test_default_check_matches_team_probability(team_file):
    mod = load_script(team_file)
    checks = mod.default_check()
    row = checks.iloc[0]
    assert row["our_value"] == pytest.approx(0.0799, abs=1e-4)
    assert row["match"] == True  # noqa: E712
    assert checks["match"].iloc[1:].isna().all()  # the S&P reference rows are printed only


def test_main_writes_outputs(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    market = make_market()
    calls = {}

    def fake_load(start, end, spread_series, **kwargs):
        calls.update(start=start, end=end, spreads=spread_series, **kwargs)
        return market

    monkeypatch.setattr(mod, "load_market_data", fake_load)
    monkeypatch.setattr(mod, "get_dataset", lambda series, start, end: make_fred())
    monkeypatch.setattr(mod, "FRED_CACHE", tmp_path / "cache.csv")
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)
    mod.main()
    plt.close("all")

    assert calls["treasury_series"] == "DGS10"
    assert calls["futures_ticker"] == "ZN=F"
    assert calls["curve_series"] == DEFAULT_CURVE
    out = tmp_path / "out"
    assert (out / "backtest_comparison.csv").exists()
    assert (out / "fred_checks.csv").exists()
    assert (out / "default_check.csv").exists()
    for slug in ("2022", "jan_jun_2020", "march_2020"):
        assert (out / slug / "sim_results.csv").exists()
        assert (out / slug / "pnl.png").exists()
    printed = capsys.readouterr().out
    assert "Backtest: ours vs team" in printed
    assert "team numbers file not found" not in printed


def test_main_placeholder_prints_notice_and_has_no_team_columns(tmp_path, monkeypatch, capsys):
    mod = load_script(tmp_path / "missing.json")
    monkeypatch.setattr(mod, "load_market_data", lambda *a, **k: make_market())
    monkeypatch.setattr(mod, "get_dataset", lambda series, start, end: make_fred())
    monkeypatch.setattr(mod, "FRED_CACHE", tmp_path / "cache.csv")
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)
    mod.main()
    plt.close("all")

    assert "team numbers file not found: using made-up anchors, no team comparison" in capsys.readouterr().out
    comparison = pd.read_csv(tmp_path / "out" / "backtest_comparison.csv")
    assert not any(col.endswith("_team") for col in comparison.columns)


def test_main_survives_fred_failure(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    market = make_market()
    monkeypatch.setattr(mod, "load_market_data", lambda *a, **k: market)

    def broken(series, start, end):
        raise FredError("FRED is down")

    monkeypatch.setattr(mod, "get_dataset", broken)
    monkeypatch.setattr(mod, "FRED_CACHE", tmp_path / "none.csv")
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)
    mod.main()
    plt.close("all")

    out = tmp_path / "out"
    assert (out / "backtest_comparison.csv").exists()
    assert not (out / "fred_checks.csv").exists()
    assert (out / "default_check.csv").exists()
    assert "FRED checks skipped" in capsys.readouterr().out


def test_main_survives_missing_fred_column(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    market = make_market()
    monkeypatch.setattr(mod, "load_market_data", lambda *a, **k: market)

    def missing_column(series, start, end):
        raise KeyError("DFEDTARU")  # FRED returned a frame without a column the checks read

    monkeypatch.setattr(mod, "get_dataset", missing_column)
    monkeypatch.setattr(mod, "FRED_CACHE", tmp_path / "none.csv")
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(plt, "show", lambda: None)
    mod.main()
    plt.close("all")

    out = tmp_path / "out"
    assert (out / "backtest_comparison.csv").exists()
    assert not (out / "fred_checks.csv").exists()
    assert "FRED checks skipped" in capsys.readouterr().out


def test_expected_end_skips_us_holiday(monkeypatch, team_file):
    mod = load_script(team_file)
    # 2026-07-06 minus one business day is 2026-07-03, the observed Independence Day (bond market closed).
    # BDay gave that holiday, DGS10 never has it, so the cache was refetched forever. The holiday calendar gives 07-02.
    monkeypatch.setattr(mod, "FRED_END", "2026-07-06")
    assert mod._expected_fred_end() == pd.Timestamp("2026-07-02")


def test_holiday_expected_date_cache_is_fresh_and_not_refetched(tmp_path, monkeypatch, team_file):
    mod = load_script(team_file)
    monkeypatch.setattr(mod, "FRED_END", "2026-07-06")
    cache = tmp_path / "fred.csv"
    monkeypatch.setattr(mod, "FRED_CACHE", cache)
    make_fred().loc[:"2026-07-02"].to_csv(cache)  # DGS10 has a value on the expected date, no value on 07-03
    calls = []
    monkeypatch.setattr(mod, "get_dataset", lambda series, start, end: calls.append((start, end)) or make_fred())
    mod.fred_checks()
    assert calls == []  # fresh: no refetch every run


def test_refetch_with_no_newer_data_keeps_cache(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    cache = tmp_path / "fred.csv"
    monkeypatch.setattr(mod, "FRED_CACHE", cache)
    stale = make_fred()
    stale.loc[pd.Timestamp("2026-12-04"), "DGS10"] = np.nan  # stale: last DGS10 is 2026-12-03
    stale.to_csv(cache)
    before = cache.read_bytes()
    calls = []

    def still_stale(series, start, end):
        calls.append((start, end))
        return make_fred().assign(DGS10=lambda f: f["DGS10"].where(f.index < pd.Timestamp("2026-12-04")))

    monkeypatch.setattr(mod, "get_dataset", still_stale)
    checks = mod.fred_checks()
    assert len(calls) == 1  # one refetch attempt, FRED has not published the expected date
    assert cache.read_bytes() == before  # the existing cache is kept, not overwritten
    assert "keeping the existing cache" in capsys.readouterr().out
    assert checks.set_index("item").loc["lower bound now, % (DFEDTARL)", "match"] == True  # noqa: E712


def test_refetch_error_falls_back_to_cache(tmp_path, monkeypatch, capsys, team_file):
    mod = load_script(team_file)
    cache = tmp_path / "fred.csv"
    monkeypatch.setattr(mod, "FRED_CACHE", cache)
    stale = make_fred()
    stale.loc[pd.Timestamp("2026-12-04"), "DGS10"] = np.nan
    stale.to_csv(cache)
    before = cache.read_bytes()

    def down(series, start, end):
        raise FredError("FRED is down")

    monkeypatch.setattr(mod, "get_dataset", down)
    checks = mod.fred_checks()
    assert cache.read_bytes() == before
    assert "Warning: FRED refetch failed" in capsys.readouterr().out
    assert checks.set_index("item").loc["lower bound now, % (DFEDTARL)", "match"] == True  # noqa: E712


def test_refetch_error_without_cache_reraises(tmp_path, monkeypatch, team_file):
    mod = load_script(team_file)
    monkeypatch.setattr(mod, "FRED_CACHE", tmp_path / "none.csv")

    def down(series, start, end):
        raise FredError("FRED is down")

    monkeypatch.setattr(mod, "get_dataset", down)
    with pytest.raises(FredError):
        mod.fred_checks()
