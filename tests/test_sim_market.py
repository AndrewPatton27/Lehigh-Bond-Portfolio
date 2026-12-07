"""Tests for sim.market: loading the FRED and Yahoo market data, with caching.

All data is synthetic: the FRED and Yahoo calls are replaced with fakes, so no network is used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yfinance as yf

from sim import market
from sim.curve import CURVE_TENORS, DEFAULT_CURVE
from sim.market import DEFAULT_CACHE_DIR, load_market_data

ROOT = Path(__file__).resolve().parents[1]


def make_raw(n=10, spreads=("BAA10Y",), start="2024-01-02"):
    """Decimal market data as load_market_data caches it: tsy, one column per spread, rf, fut.

    FRED has no tsy on row 3 (a holiday) and CME has no fut on row 5 (its own holiday).
    """
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(index=idx)
    raw["tsy"] = 0.04 + np.cumsum(np.r_[0, rng.normal(0, 0.0005, n - 1)])
    for k, sid in enumerate(spreads):
        raw[sid] = 0.01 + 0.002 * k + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    raw["rf"] = 0.05
    raw["fut"] = 110 - np.arange(n) * 0.1
    raw.iloc[3, raw.columns.get_loc("tsy")] = np.nan  # FRED holiday
    raw.iloc[5, raw.columns.get_loc("fut")] = np.nan  # CME holiday
    return raw


def cache_name(start, end, spreads=("BAA10Y",), treasury="DGS5", ticker="ZF=F"):
    return f"sim_market_data_{treasury}_{'_'.join(spreads)}_{ticker.replace('=', '')}_{start}_{end}.csv"


class TestDefaults:
    def test_default_cache_dir_is_repo_data_raw(self):
        assert DEFAULT_CACHE_DIR == ROOT / "data" / "raw"


class TestLoadMarketData:
    def test_reads_cache(self, tmp_path):
        raw = make_raw()
        raw.to_csv(tmp_path / cache_name("a", "b"))
        df = load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        assert len(df) == 8  # the FRED gap and the CME holiday are both dropped
        assert not df.isna().any().any()
        assert raw.index[3] not in df.index and raw.index[5] not in df.index

    def test_prints_count_of_dropped_days(self, tmp_path, capsys):
        make_raw().to_csv(tmp_path / cache_name("a", "b"))
        load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        assert "8 trading days in both FRED and Yahoo, 2 dropped" in capsys.readouterr().out

    def test_downloads_and_caches(self, tmp_path, monkeypatch):
        raw = make_raw()
        calls = {}

        def fake_dataset(series, s, e):
            calls.update(series=dict(series), start=s, end=e)
            return raw[list(series)] * 100  # FRED gives percent

        def fake_download(ticker, start, end, **kw):
            calls.update(ticker=ticker, yahoo_end=end, auto_adjust=kw.get("auto_adjust"))
            return pd.DataFrame({"Close": raw.fut})

        monkeypatch.setattr(market, "get_dataset", fake_dataset)
        monkeypatch.setattr(yf, "download", fake_download)
        df = load_market_data("2024-01-02", "2024-01-15", "BAA10Y", cache_dir=tmp_path / "raw")
        assert calls["series"] == {"tsy": "DGS5", "rf": "DGS3MO", "BAA10Y": "BAA10Y"}
        assert calls["ticker"] == "ZF=F" and calls["yahoo_end"] == "2024-01-16"  # Yahoo end is exclusive
        assert calls["auto_adjust"] is False
        assert (tmp_path / "raw" / "sim_market_data_DGS5_BAA10Y_ZFF_2024-01-02_2024-01-15.csv").exists()
        assert df.tsy.iloc[0] == pytest.approx(raw.tsy.iloc[0])  # percent converted to decimal
        assert df.BAA10Y.iloc[0] == pytest.approx(raw.BAA10Y.iloc[0])

    def test_refresh_downloads_again(self, tmp_path, monkeypatch):
        raw = make_raw()
        raw.to_csv(tmp_path / cache_name("a", "b"))
        calls = []
        monkeypatch.setattr(market, "get_dataset", lambda series, s, e: calls.append(1) or raw[list(series)] * 100)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        load_market_data("2024-01-02", "2024-01-15", "BAA10Y", cache_dir=tmp_path, refresh=True)
        assert calls == [1]

    def test_cached_run_makes_no_download(self, tmp_path, monkeypatch):
        make_raw().to_csv(tmp_path / cache_name("a", "b"))

        def no_download(*a, **kw):
            raise AssertionError("cache should be used")

        monkeypatch.setattr(market, "get_dataset", no_download)
        monkeypatch.setattr(yf, "download", no_download)
        assert len(load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)) == 8

    @pytest.mark.parametrize("col", ["tsy", "BAA10Y", "rf"])
    def test_day_with_missing_fred_value_dropped(self, tmp_path, col):
        raw = make_raw()
        raw.iloc[7, raw.columns.get_loc(col)] = np.nan  # FRED closed on a day Yahoo traded
        raw.to_csv(tmp_path / cache_name("a", "b"))
        df = load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        assert len(df) == 7 and raw.index[7] not in df.index  # rows 3, 5 and 7 dropped
        assert not df.isna().any().any()


class TestSpreadColumns:
    def test_two_spreads_are_columns_named_by_fred_id(self, tmp_path):
        raw = make_raw(spreads=("AAA10Y", "BAA10Y"))
        raw.to_csv(tmp_path / cache_name("a", "b", ("AAA10Y", "BAA10Y")))
        df = load_market_data("a", "b", ["AAA10Y", "BAA10Y"], cache_dir=tmp_path)
        assert {"tsy", "rf", "fut", "AAA10Y", "BAA10Y"} == set(df.columns)
        assert "oas" not in df.columns
        assert df.AAA10Y.iloc[0] == pytest.approx(raw.AAA10Y.iloc[0])
        assert df.BAA10Y.iloc[0] == pytest.approx(raw.BAA10Y.iloc[0])

    def test_two_spreads_download_asks_fred_for_both(self, tmp_path, monkeypatch):
        raw = make_raw(spreads=("AAA10Y", "BAA10Y"))
        seen = {}

        def fake_dataset(series, s, e):
            seen["series"] = dict(series)
            return raw[list(series)] * 100

        monkeypatch.setattr(market, "get_dataset", fake_dataset)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        df = load_market_data("2024-01-02", "2024-01-15", ["AAA10Y", "BAA10Y"], cache_dir=tmp_path)
        assert seen["series"] == {"tsy": "DGS5", "rf": "DGS3MO", "AAA10Y": "AAA10Y", "BAA10Y": "BAA10Y"}
        assert (tmp_path / "sim_market_data_DGS5_AAA10Y_BAA10Y_ZFF_2024-01-02_2024-01-15.csv").exists()
        assert {"AAA10Y", "BAA10Y"} <= set(df.columns)

    def test_duplicate_spread_ids_kept_once(self, tmp_path):
        raw = make_raw()
        raw.to_csv(tmp_path / cache_name("a", "b"))  # one spread, so the name has one id
        df = load_market_data("a", "b", ["BAA10Y", "BAA10Y"], cache_dir=tmp_path)
        assert list(df.columns) == ["tsy", "BAA10Y", "rf", "fut"]
        assert len(df) == 8

    def test_duplicate_spread_ids_not_asked_twice_from_fred(self, tmp_path, monkeypatch):
        raw = make_raw(spreads=("AAA10Y", "BAA10Y"))
        seen = {}

        def fake_dataset(series, s, e):
            seen["series"] = dict(series)
            return raw[list(series)] * 100

        monkeypatch.setattr(market, "get_dataset", fake_dataset)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        load_market_data("2024-01-02", "2024-01-15", ["AAA10Y", "BAA10Y", "AAA10Y"], cache_dir=tmp_path)
        assert list(seen["series"]) == ["tsy", "rf", "AAA10Y", "BAA10Y"]  # first occurrence kept, order preserved
        assert (tmp_path / "sim_market_data_DGS5_AAA10Y_BAA10Y_ZFF_2024-01-02_2024-01-15.csv").exists()


class TestCacheName:
    def test_one_spread_keeps_todays_file_name(self, tmp_path, monkeypatch):
        monkeypatch.setattr(market, "get_dataset", lambda series, s, e: make_raw()[list(series)] * 100)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": make_raw().fut}))
        load_market_data("2020-01-02", "2025-01-02", "BAA10Y", cache_dir=tmp_path)
        assert (tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_2020-01-02_2025-01-02.csv").exists()

    def test_two_spreads_joined_in_order(self, tmp_path):
        make_raw(spreads=("AAA10Y", "BAA10Y")).to_csv(tmp_path / "sim_market_data_DGS5_AAA10Y_BAA10Y_ZFF_a_b.csv")
        df = load_market_data("a", "b", ["AAA10Y", "BAA10Y"], cache_dir=tmp_path)
        assert len(df) == 8

    def test_zn_cache_name(self, tmp_path):
        make_raw().to_csv(tmp_path / "sim_market_data_DGS10_BAA10Y_ZNF_a_b.csv")
        df = load_market_data("a", "b", "BAA10Y", treasury_series="DGS10", futures_ticker="ZN=F", cache_dir=tmp_path)
        assert len(df) == 8


class TestLegacyCache:
    def test_oas_column_renamed_to_spread_id(self, tmp_path):
        raw = make_raw()
        raw.rename(columns={"BAA10Y": "oas"}).to_csv(tmp_path / cache_name("a", "b"))
        df = load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        assert "oas" not in df.columns and "BAA10Y" in df.columns
        assert df.BAA10Y.iloc[0] == pytest.approx(raw.BAA10Y.iloc[0])

    def test_oas_cache_with_two_spreads_raises(self, tmp_path):
        make_raw().rename(columns={"BAA10Y": "oas"}).to_csv(tmp_path / cache_name("a", "b", ("AAA10Y", "BAA10Y")))
        with pytest.raises(ValueError, match="refresh=True"):
            load_market_data("a", "b", ["AAA10Y", "BAA10Y"], cache_dir=tmp_path)

    def test_cache_missing_a_spread_column_raises(self, tmp_path):
        make_raw().to_csv(tmp_path / cache_name("a", "b", ("AAA10Y", "BAA10Y")))
        with pytest.raises(ValueError, match="AAA10Y"):
            load_market_data("a", "b", ["AAA10Y", "BAA10Y"], cache_dir=tmp_path)


class TestProvenance:
    def test_attrs_set_on_cached_run(self, tmp_path):
        make_raw().to_csv(tmp_path / cache_name("a", "b"))
        df = load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        assert df.attrs == {
            "treasury_series": "DGS5", "futures_ticker": "ZF=F",
            "rf_series": "DGS3MO", "spread_series": ["BAA10Y"], "curve_series": None,
        }

    def test_attrs_set_on_download(self, tmp_path, monkeypatch):
        raw = make_raw(spreads=("AAA10Y", "BAA10Y"))
        monkeypatch.setattr(market, "get_dataset", lambda series, s, e: raw[list(series)] * 100)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        df = load_market_data("2024-01-02", "2024-01-15", ["AAA10Y", "BAA10Y"], treasury_series="DGS10",
                              futures_ticker="ZN=F", rf_series="DGS1", cache_dir=tmp_path)
        assert df.attrs == {
            "treasury_series": "DGS10", "futures_ticker": "ZN=F",
            "rf_series": "DGS1", "spread_series": ["AAA10Y", "BAA10Y"], "curve_series": None,
        }


class TestMissingDaysReport:
    def test_prints_missing_days_per_column(self, tmp_path, capsys):
        make_raw().to_csv(tmp_path / cache_name("a", "b"))  # tsy missing on 1 day, fut on 1 day
        load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        out = capsys.readouterr().out
        assert "missing days: tsy 1, fut 1" in out
        assert "8 trading days in both FRED and Yahoo, 2 dropped" in out

    def test_no_missing_line_when_complete(self, tmp_path, capsys):
        make_raw().ffill().to_csv(tmp_path / cache_name("a", "b"))
        load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        out = capsys.readouterr().out
        assert "missing days" not in out
        assert "10 trading days in both FRED and Yahoo, 0 dropped" in out

    def test_more_than_half_dropped_raises(self, tmp_path):
        raw = make_raw().ffill()
        raw.iloc[:6, raw.columns.get_loc("BAA10Y")] = np.nan  # 6 of 10 dropped
        raw.to_csv(tmp_path / cache_name("a", "b"))
        with pytest.raises(ValueError, match="BAA10Y") as err:
            load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)
        assert "shorter window" in str(err.value)

    def test_exactly_half_dropped_does_not_raise(self, tmp_path):
        raw = make_raw().ffill()
        raw.iloc[:5, raw.columns.get_loc("BAA10Y")] = np.nan  # 5 of 10 dropped
        raw.to_csv(tmp_path / cache_name("a", "b"))
        assert len(load_market_data("a", "b", "BAA10Y", cache_dir=tmp_path)) == 5


class TestRfInCacheName:
    def test_default_rf_not_in_name(self, tmp_path, monkeypatch):
        raw = make_raw()
        monkeypatch.setattr(market, "get_dataset", lambda series, s, e: raw[list(series)] * 100)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        load_market_data("2024-01-02", "2024-01-15", "BAA10Y", cache_dir=tmp_path)
        assert (tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_2024-01-02_2024-01-15.csv").exists()

    def test_non_default_rf_in_name(self, tmp_path, monkeypatch):
        raw = make_raw()
        monkeypatch.setattr(market, "get_dataset", lambda series, s, e: raw[list(series)] * 100)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        load_market_data("2024-01-02", "2024-01-15", "BAA10Y", rf_series="DGS1", cache_dir=tmp_path)
        assert (tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_rfDGS1_2024-01-02_2024-01-15.csv").exists()

    def test_cached_non_default_rf_file_found(self, tmp_path):
        make_raw().to_csv(tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_rfDGS1_a_b.csv")
        df = load_market_data("a", "b", "BAA10Y", rf_series="DGS1", cache_dir=tmp_path)
        assert len(df) == 8


class TestBadInput:
    @pytest.mark.parametrize("spreads", [[], ""])
    def test_no_spread_series_raises(self, tmp_path, spreads):
        with pytest.raises(ValueError, match="at least one"):
            load_market_data("a", "b", spreads, cache_dir=tmp_path)

    @pytest.mark.parametrize("spreads", ["tsy", ["BAA10Y", "rf"]])
    def test_spread_named_like_own_column_raises(self, tmp_path, spreads):
        with pytest.raises(ValueError, match="clashes"):
            load_market_data("a", "b", spreads, cache_dir=tmp_path)


def make_curve_raw(curve_ids, n=10):
    """make_raw plus one decimal column per curve id, named curve_<id>, rising with tenor."""
    raw = make_raw(n=n)
    for sid in curve_ids:
        raw[f"curve_{sid}"] = raw["tsy"] + CURVE_TENORS[sid] * 0.001  # a slope, so each column differs
    return raw


class TestCurveSeries:
    def test_curve_columns_downloaded_and_converted(self, tmp_path, monkeypatch):
        ids = ["DGS3MO", "DGS5", "DGS10"]
        raw = make_curve_raw(ids)
        seen = {}

        def fake_dataset(series, s, e):
            seen["series"] = dict(series)
            return raw[list(series)] * 100  # FRED gives percent

        monkeypatch.setattr(market, "get_dataset", fake_dataset)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        df = load_market_data("2024-01-02", "2024-01-15", "BAA10Y", curve_series=ids, cache_dir=tmp_path)
        assert seen["series"]["curve_DGS5"] == "DGS5" and seen["series"]["curve_DGS10"] == "DGS10"
        assert {"curve_DGS3MO", "curve_DGS5", "curve_DGS10"} <= set(df.columns)
        assert df.curve_DGS10.iloc[0] == pytest.approx(raw.curve_DGS10.iloc[0])  # percent converted to decimal

    def test_curve_columns_required_in_cache(self, tmp_path):
        raw = make_curve_raw(["DGS2", "DGS10"])
        raw.drop(columns=["curve_DGS10"]).to_csv(tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_curve-DGS2-DGS10_a_b.csv")
        with pytest.raises(ValueError, match="curve_DGS10") as err:
            load_market_data("a", "b", "BAA10Y", curve_series=["DGS2", "DGS10"], cache_dir=tmp_path)
        assert "refresh=True" in str(err.value)

    def test_default_curve_cache_name_uses_curve_prefix(self, tmp_path):
        make_curve_raw(DEFAULT_CURVE).to_csv(tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_curve_a_b.csv")
        df = load_market_data("a", "b", "BAA10Y", curve_series=DEFAULT_CURVE, cache_dir=tmp_path)
        assert len(df) == 8

    def test_custom_curve_cache_name_lists_sorted_ids(self, tmp_path, monkeypatch):
        raw = make_curve_raw(["DGS2", "DGS10"])
        monkeypatch.setattr(market, "get_dataset", lambda series, s, e: raw[list(series)] * 100)
        monkeypatch.setattr(yf, "download", lambda *a, **kw: pd.DataFrame({"Close": raw.fut}))
        load_market_data("2024-01-02", "2024-01-15", "BAA10Y", curve_series=["DGS10", "DGS2"], cache_dir=tmp_path)
        assert (tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_curve-DGS2-DGS10_2024-01-02_2024-01-15.csv").exists()

    def test_no_curve_keeps_old_cache_name(self, tmp_path):
        make_raw().to_csv(tmp_path / cache_name("a", "b"))
        df = load_market_data("a", "b", "BAA10Y", curve_series=None, cache_dir=tmp_path)
        assert len(df) == 8 and "curve" not in " ".join(df.columns)
        assert df.attrs["curve_series"] is None

    def test_attrs_hold_sorted_curve_ids(self, tmp_path):
        make_curve_raw(["DGS10", "DGS2"]).to_csv(tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_curve-DGS2-DGS10_a_b.csv")
        df = load_market_data("a", "b", "BAA10Y", curve_series=["DGS10", "DGS2"], cache_dir=tmp_path)
        assert df.attrs["curve_series"] == ["DGS2", "DGS10"]

    def test_default_curve_attrs(self, tmp_path):
        make_curve_raw(DEFAULT_CURVE).to_csv(tmp_path / "sim_market_data_DGS5_BAA10Y_ZFF_curve_a_b.csv")
        df = load_market_data("a", "b", "BAA10Y", curve_series=DEFAULT_CURVE, cache_dir=tmp_path)
        assert df.attrs["curve_series"] == list(DEFAULT_CURVE)

    def test_unknown_curve_id_raises(self, tmp_path):
        with pytest.raises(ValueError, match="unknown"):
            load_market_data("a", "b", "BAA10Y", curve_series=["DGS5", "DGS99"], cache_dir=tmp_path)


class TestCacheExpiry:
    """A recent window's cache is downloaded again when it stops too long before the data should.

    Fake today is 2024-01-17 (a Wednesday). make_raw(n) has business days from 2024-01-02.
    """

    TODAY = pd.Timestamp("2024-01-17")

    def setup_fakes(self, monkeypatch, full):
        """Replace the FRED and Yahoo downloads with fakes that return `full` and count the calls."""
        calls = []

        def fake_dataset(series, s, e):
            calls.append("fred")
            return full[list(series)] * 100

        def fake_download(*a, **kw):
            calls.append("yahoo")
            return pd.DataFrame({"Close": full.fut})

        monkeypatch.setattr(market, "_today", lambda: self.TODAY)
        monkeypatch.setattr(market, "get_dataset", fake_dataset)
        monkeypatch.setattr(yf, "download", fake_download)
        return calls

    def no_download(self, monkeypatch):
        """Make any download fail, to show the cache was used."""
        def fail(*a, **kw):
            raise AssertionError("cache should be used")

        monkeypatch.setattr(market, "_today", lambda: self.TODAY)
        monkeypatch.setattr(market, "get_dataset", fail)
        monkeypatch.setattr(yf, "download", fail)

    def test_stale_recent_cache_is_downloaded_again(self, tmp_path, monkeypatch, capsys):
        make_raw(n=6).to_csv(tmp_path / cache_name("2024-01-02", "2024-01-17"))  # last day 2024-01-09
        calls = self.setup_fakes(monkeypatch, make_raw(n=12))
        df = load_market_data("2024-01-02", "2024-01-17", "BAA10Y", cache_dir=tmp_path)
        assert calls == ["fred", "yahoo"]
        assert len(df) == 10  # the fresh download: 12 days, 2 dropped
        out = capsys.readouterr().out
        # the cache's end is its last day with every column: 2024-01-09 has no Yahoo close (row 5),
        # so the end is 2024-01-08 (the previous business day)
        assert "downloading again" in out and "2024-01-08" in out

    def test_missing_fred_column_at_the_end_makes_cache_stale(self, tmp_path, monkeypatch):
        # Yahoo has today's close, but BAA10Y is NaN on the last 4 business days (2024-01-12 to 01-17).
        # The last complete day is 2024-01-11, 4 business days before today, so the cache is stale.
        # Counting the last index instead would call it fresh.
        cached = make_raw(n=12)
        cached.iloc[8:, cached.columns.get_loc("BAA10Y")] = np.nan
        cached.to_csv(tmp_path / cache_name("2024-01-02", "2024-01-17"))
        calls = self.setup_fakes(monkeypatch, make_raw(n=12))
        load_market_data("2024-01-02", "2024-01-17", "BAA10Y", cache_dir=tmp_path)
        assert calls == ["fred", "yahoo"]

    def test_fresh_recent_cache_is_used(self, tmp_path, monkeypatch):
        make_raw(n=12).to_csv(tmp_path / cache_name("2024-01-02", "2024-01-17"))  # last day is today
        self.no_download(monkeypatch)
        assert len(load_market_data("2024-01-02", "2024-01-17", "BAA10Y", cache_dir=tmp_path)) == 10

    @pytest.mark.parametrize("n, last, stale", [(9, "2024-01-12", False), (8, "2024-01-11", True)])
    def test_three_business_day_boundary(self, tmp_path, monkeypatch, n, last, stale):
        # Friday 12 to Wednesday 17 is 3 business days (not stale); Thursday 11 is 4 (stale).
        make_raw(n=n).to_csv(tmp_path / cache_name("2024-01-02", "2024-01-17"))
        calls = self.setup_fakes(monkeypatch, make_raw(n=12))
        load_market_data("2024-01-02", "2024-01-17", "BAA10Y", cache_dir=tmp_path)
        assert (calls == ["fred", "yahoo"]) is stale

    def test_old_window_never_expires(self, tmp_path, monkeypatch):
        make_raw(n=6).to_csv(tmp_path / cache_name("2024-01-02", "2024-01-17"))  # stale, but the end is old
        monkeypatch.setattr(market, "_today", lambda: pd.Timestamp("2024-06-01"))
        calls = []
        monkeypatch.setattr(market, "get_dataset", lambda *a, **kw: calls.append(1))
        monkeypatch.setattr(yf, "download", lambda *a, **kw: calls.append(1))
        assert len(load_market_data("2024-01-02", "2024-01-17", "BAA10Y", cache_dir=tmp_path)) == 4
        assert calls == []

    def test_future_end_uses_today_as_reference(self, tmp_path, monkeypatch):
        # end is after today, so the reference is today: a cache ending today is fresh.
        make_raw(n=12).to_csv(tmp_path / cache_name("2024-01-02", "2024-02-28"))
        self.no_download(monkeypatch)
        assert len(load_market_data("2024-01-02", "2024-02-28", "BAA10Y", cache_dir=tmp_path)) == 10


class TestYahooGuard:
    def test_single_row_result_stays_a_series(self, monkeypatch):
        one = pd.DataFrame({"Close": [110.0]}, index=pd.DatetimeIndex(["2024-01-02"]))
        monkeypatch.setattr(yf, "download", lambda *a, **kw: one)
        fut = market._download_futures("ZF=F", "2024-01-02", "2024-01-02")
        assert isinstance(fut, pd.Series) and len(fut) == 1
        assert fut.iloc[0] == pytest.approx(110.0) and fut.name == "fut"

    def test_empty_result_raises_naming_the_ticker(self, monkeypatch):
        empty = pd.DataFrame({"Close": pd.Series(dtype=float)})
        monkeypatch.setattr(yf, "download", lambda *a, **kw: empty)
        with pytest.raises(ValueError, match="ZF=F"):
            market._download_futures("ZF=F", "2024-01-02", "2024-01-15")
