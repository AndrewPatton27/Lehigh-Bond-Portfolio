"""Tests for rates.fred_api. Network is mocked: no FRED calls, no API key needed."""
import io
import os
from datetime import date, datetime, timedelta
from unittest import mock

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("FRED_API_KEY", "x" * 32)

from fred import fred_api  # noqa: E402


def fake_resp(payload, status=200):
    r = mock.Mock()
    r.json.return_value = payload
    r.status_code = status
    r.headers = {"Content-Type": "application/json"}
    r.text = str(payload)
    return r


OBS = [
    {"date": "2026-11-02", "value": "4.123456"},
    {"date": "2026-11-03", "value": "."},
    {"date": "2026-11-04", "value": "4.10"},
]


# =========================================================== fred_api
class TestApiKey:
    def test_present(self, monkeypatch):
        monkeypatch.setenv("FRED_API_KEY", "  abc  ")
        assert fred_api.get_api_key() == "abc"

    def test_blank_raises_fred_error(self, monkeypatch):
        monkeypatch.setenv("FRED_API_KEY", "   ")
        with pytest.raises(fred_api.FredError):
            fred_api.get_api_key()

    def test_missing_raises_fred_error(self, monkeypatch):
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        monkeypatch.setattr(fred_api, "_ENV_LOADED", True)  # keep a real .env from supplying the key
        with pytest.raises(fred_api.FredError):
            fred_api.get_api_key()


class TestFredGet:
    def test_ok_and_key_injected(self):
        with mock.patch.object(fred_api.requests, "get", return_value=fake_resp({"a": 1})) as g:
            assert fred_api.fred_get("series", series_id="X") == {"a": 1}
        p = g.call_args.kwargs["params"]
        assert p["file_type"] == "json" and p["series_id"] == "X" and len(p["api_key"]) == 32
        assert g.call_args.kwargs["timeout"] == 30

    def test_error_message(self):
        with mock.patch.object(fred_api.requests, "get",
                               return_value=fake_resp({"error_code": 400, "error_message": "bad"})):
            with pytest.raises(fred_api.FredError, match="400"):
                fred_api.fred_get("series")

    def test_network_error_hides_key(self):
        import requests
        exc = requests.ConnectionError("https://x?api_key=SECRET")
        with mock.patch.object(fred_api.requests, "get", side_effect=exc):
            with pytest.raises(fred_api.FredError) as e:
                fred_api.fred_get("series")
        assert "SECRET" not in str(e.value) and e.value.__cause__ is None

    def test_invalid_json(self):
        r = fake_resp(None)
        r.json.side_effect = ValueError
        r.text = "<html>"
        with mock.patch.object(fred_api.requests, "get", return_value=r):
            with pytest.raises(fred_api.FredError, match="invalid"):
                fred_api.fred_get("series")


class TestToSeries:
    def test_values_exact(self):
        s = fred_api._to_series(OBS, "DGS10")
        assert s.dtype == float and s.name == "DGS10"
        assert s.iloc[0] == 4.123456 and s.iloc[2] == 4.10
        assert np.isnan(s.iloc[1])
        assert isinstance(s.index, pd.DatetimeIndex)

    def test_empty(self):
        with pytest.raises(fred_api.FredError):
            fred_api._to_series([], "X")

    def test_percent_to_decimal_roundtrip(self):
        # FRED quotes 2 decimals; /100 must survive to <1e-15
        for v in ["4.88", "0.01", "5.27", "3.99"]:
            assert abs(float(v) / 100 - round(float(v) / 100, 6)) < 1e-15


class TestGetters:
    def test_get_series_params(self):
        with mock.patch.object(fred_api, "fred_get", return_value={"observations": OBS}) as fg:
            s = fred_api.get_series("DGS5", start="2020-01-01", end="2026-01-01")
        assert fg.call_args.kwargs == {"series_id": "DGS5", "observation_start": "2020-01-01",
                                       "observation_end": "2026-01-01"}
        assert len(s) == 3

    def test_get_latest_sorted_ascending(self):
        with mock.patch.object(fred_api, "fred_get", return_value={"observations": list(reversed(OBS))}) as fg:
            s = fred_api.get_latest("DGS5", n=3)
        assert s.index.is_monotonic_increasing
        assert fg.call_args.kwargs["limit"] == 3 and fg.call_args.kwargs["sort_order"] == "desc"

    def test_series_info(self):
        with mock.patch.object(fred_api, "fred_get", return_value={"seriess": [{"id": "DGS10"}]}):
            assert fred_api.get_series_info("DGS10") == {"id": "DGS10"}
        with mock.patch.object(fred_api, "fred_get", return_value={"seriess": []}):
            with pytest.raises(fred_api.FredError):
                fred_api.get_series_info("NOPE")

    def test_search(self):
        res = [{"id": "A", "title": "t", "frequency_short": "D", "units_short": "%", "extra": 1}]
        with mock.patch.object(fred_api, "fred_get", return_value={"seriess": res}):
            df = fred_api.search_series("treasury")
        assert list(df.columns) == ["id", "title", "frequency_short", "units_short"]


def make_frame():
    idx = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04",
                          "2026-01-05", "2026-01-06", "2026-01-07"])
    return pd.DataFrame({
        "A": [1.0, np.nan, np.nan, np.nan, np.nan, 6.0, 7.0],  # 4-day gap
        "B": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0],             # 1-day gap
    }, index=idx)


class TestDataset:
    def test_get_dataset_outer_join(self):
        a = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
        b = pd.Series([np.nan, 3.0], index=pd.to_datetime(["2026-01-01", "2026-01-03"]))
        with mock.patch.object(fred_api, "get_series", side_effect=[a, b]):
            df = fred_api.get_dataset({"A": "a", "B": "b"})
        assert len(df) == 3 and df.index.name == "date"

    def test_get_dataset_ffill_unlimited(self):
        a = pd.Series([1.0] + [np.nan] * 30 + [2.0],
                      index=pd.date_range("2026-01-01", periods=32))
        b = pd.Series(1.0, index=a.index)
        with mock.patch.object(fred_api, "get_series", side_effect=[a, b]):
            df = fred_api.get_dataset({"A": "a", "B": "b"}, ffill=True)
        # 30-day stale value silently carried: fill_gaps caps at 3, get_dataset does not
        assert df["A"].isna().sum() == 0

    def test_fill_gaps(self):
        df = make_frame()
        f3 = fred_api.fill_gaps(df, 3)
        assert f3["A"].isna().sum() == 1 and f3["B"].isna().sum() == 0
        assert f3["A"].iloc[3] == 1.0  # carried forward exactly
        assert fred_api.fill_gaps(df, 0).equals(df)
        assert fred_api.fill_gaps(df, None)["A"].isna().sum() == 0

    def test_drop_missing(self):
        df = make_frame()
        assert len(fred_api.drop_missing(df)) == 3
        assert len(fred_api.drop_missing(df, ["B"])) == 6

    def test_clean_dataset_default_does_not_fill(self):
        """Module docstring says clean_dataset leaves 'short gaps filled', but default fill_limit=0."""
        df = make_frame()
        out = fred_api.clean_dataset(df)
        assert len(out) == 3  # B's 1-day gap dropped instead of filled
        assert len(fred_api.clean_dataset(df, 3)) == 6

    def test_report_missing(self, capsys):
        fred_api.report_missing(make_frame())
        out = capsys.readouterr().out
        assert "A: 4 missing" in out and "B: 1 missing" in out

    def test_report_missing_empty(self):
        empty = pd.DataFrame({"A": []}, index=pd.DatetimeIndex([]))
        fred_api.report_missing(empty)  # NaT formatting


# =========================================================== retries, errors, lazy .env
class TestLazyEnv:
    def test_importing_does_not_read_dotenv(self):
        """The module reads .env only when a key is needed (no load_dotenv call at import)."""
        import importlib
        with mock.patch("dotenv.load_dotenv") as ld:
            importlib.reload(fred_api)
        ld.assert_not_called()

    def test_dotenv_is_loaded_once(self, monkeypatch):
        monkeypatch.setattr(fred_api, "_ENV_LOADED", False)
        monkeypatch.setenv("FRED_API_KEY", "k" * 32)
        with mock.patch.object(fred_api, "find_dotenv", return_value="/made/up/.env") as fd,                 mock.patch.object(fred_api, "load_dotenv") as ld:
            fred_api.get_api_key()
            fred_api.get_api_key()
        fd.assert_called_once_with(usecwd=True)
        ld.assert_called_once_with("/made/up/.env")


class TestRetries:
    @pytest.fixture
    def sleeps(self, monkeypatch):
        calls = []
        monkeypatch.setattr(fred_api, "_sleep", lambda s: calls.append(s))
        return calls

    def test_429_then_success_retries_with_backoff(self, sleeps):
        replies = [fake_resp({}, 429), fake_resp({}, 503), fake_resp({"ok": 1})]
        with mock.patch.object(fred_api.requests, "get", side_effect=replies) as g:
            assert fred_api.fred_get("series") == {"ok": 1}
        assert g.call_count == 3
        assert sleeps == [1, 2]

    def test_gives_up_after_three_retries(self, sleeps):
        with mock.patch.object(fred_api.requests, "get", return_value=fake_resp({}, 500)) as g:
            with pytest.raises(fred_api.FredError, match="500"):
                fred_api.fred_get("series")
        assert g.call_count == 4  # 1 attempt + 3 retries
        assert sleeps == [1, 2, 4]

    def test_other_status_is_not_retried(self, sleeps):
        with mock.patch.object(fred_api.requests, "get", return_value=fake_resp({}, 404)) as g:
            with pytest.raises(fred_api.FredError, match="404"):
                fred_api.fred_get("series")
        assert g.call_count == 1 and sleeps == []

    def test_non_200_with_fred_message_shows_it(self, sleeps):
        r = fake_resp({"error_code": 400, "error_message": "Bad series"}, 400)
        with mock.patch.object(fred_api.requests, "get", return_value=r):
            with pytest.raises(fred_api.FredError, match="Bad series"):
                fred_api.fred_get("series")

    def test_key_is_redacted_from_error_text(self, monkeypatch, sleeps):
        key = "k" * 32
        monkeypatch.setenv("FRED_API_KEY", key)
        r = fake_resp({}, 404)
        r.text = f"not found for key {key}"
        with mock.patch.object(fred_api.requests, "get", return_value=r):
            with pytest.raises(fred_api.FredError) as e:
                fred_api.fred_get("series")
        assert key not in str(e.value) and "***" in str(e.value)

    def test_redact_helper(self):
        assert fred_api._redact("a SECRET b", "SECRET") == "a *** b"
        assert fred_api._redact("text", "") == "text"


class TestMissingFields:
    @pytest.mark.parametrize("call", [
        lambda: fred_api.get_series("DGS5"),
        lambda: fred_api.get_latest("DGS5"),
    ])
    def test_no_observations_key_is_a_fred_error(self, call):
        with mock.patch.object(fred_api, "fred_get", return_value={"count": 0}):
            with pytest.raises(fred_api.FredError, match="observations"):
                call()

    def test_no_seriess_key_is_a_fred_error(self):
        with mock.patch.object(fred_api, "fred_get", return_value={}):
            with pytest.raises(fred_api.FredError, match="seriess"):
                fred_api.get_series_info("DGS5")
            with pytest.raises(fred_api.FredError, match="seriess"):
                fred_api.search_series("treasury")

    def test_non_object_json_is_a_fred_error(self):
        with mock.patch.object(fred_api.requests, "get", return_value=fake_resp([1, 2])):
            with pytest.raises(fred_api.FredError, match="not an object"):
                fred_api.fred_get("series")
