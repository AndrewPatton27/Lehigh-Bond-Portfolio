# All numbers below are made up; no Bloomberg data.
"""Tests for src/sim/backtest.py: the period backtest of one bond on any spread source, and the comparison tables.

All data is synthetic. make_market() is built here from made-up series. The check that run_period() matches a
direct engine run uses the same made-up data, so it does not depend on the Finance script.
"""

import json

import matplotlib

matplotlib.use("Agg")  # no window; must be set before anything imports pyplot

import numpy as np
import pandas as pd
import pytest

from bonds.bond import Bond
from sim import DEFAULT_CURVE, ZN, HedgeConfig, HedgeSimulation, Position, SimPortfolio, hedge_effectiveness
from sim import backtest as bt
from sim.curve import CURVE_TENORS, curve_columns

P1 = ("2020-01-02", "2020-02-28")  # first test period
P2 = ("2020-03-02", "2020-06-30")  # second test period
BOND = Bond("Test Corp", 0.05, "2029-03-01", face=10_000_000)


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


def config():
    """Hedge settings used by the tests: the 10-year future, monthly rebalance, $9 a contract, the default curve."""
    return HedgeConfig(ZN, 21, 9.0, curve_series=DEFAULT_CURVE)


def level_spread(market, name, level=0.01):
    """A made-up spread: BAA10Y's daily moves, set to start at `level`."""
    base = market["BAA10Y"]
    return (base - base.iloc[0] + level).rename(name)


def run(market, spread, period, source="proxy"):
    """Run run_period() for one of the test periods."""
    start, end = period
    return bt.run_period(market, BOND, spread, start, end, config(), source)


# ---- anchored_spread ----------------------------------------------------------------------------------

def test_anchored_spread_sets_level_and_keeps_changes():
    idx = pd.bdate_range("2020-01-01", "2020-01-31")
    rng = np.random.default_rng(1)
    series = pd.Series(0.01 + np.cumsum(rng.normal(0, 0.0001, len(idx))), index=idx)
    out = bt.anchored_spread(series, "2020-01-10", 0.011, "ATT_TEST")
    assert out.name == "ATT_TEST"
    assert out.index.equals(series.index)
    assert out.loc["2020-01-10"] == pytest.approx(0.011)
    np.testing.assert_allclose(out.diff().dropna().to_numpy(), series.diff().dropna().to_numpy(), atol=1e-15)


def test_anchored_spread_before_data_raises():
    idx = pd.bdate_range("2020-01-01", "2020-01-31")
    series = pd.Series(0.01, index=idx)
    with pytest.raises(ValueError, match="before the market data starts"):
        bt.anchored_spread(series, "2019-12-31", 0.01, "ATT_TEST")


def test_anchored_spread_without_a_value_on_or_before_anchor_raises():
    idx = pd.bdate_range("2020-01-01", "2020-01-31")
    series = pd.Series(0.01, index=idx)
    series.iloc[:3] = np.nan  # no value on 2020-01-01 to 2020-01-03
    with pytest.raises(ValueError, match="on or before the anchor"):
        bt.anchored_spread(series, "2020-01-03", 0.01, "ATT_TEST")


# ---- run_period ---------------------------------------------------------------------------------------

def test_run_period_matches_direct_simulation():
    # With no dropped days, run_period() is the same as one engine run on the market data up to the end date.
    market = make_market()
    spread = bt.anchored_spread(market["BAA10Y"], "2020-02-21", 0.0125, "proxy")
    new = bt.run_period(market, BOND, spread, *P2, config(), "proxy")
    data = market.copy()
    data["proxy"] = spread.reindex(market.index)
    data = data.loc[:P2[1]]
    direct = HedgeSimulation(SimPortfolio([Position(BOND, "proxy")]), data, config()).run(start=P2[0])
    pd.testing.assert_frame_equal(new, direct, check_exact=True)


def test_run_period_sets_attrs_and_leaves_market_alone():
    market = make_market(end="2020-06-30")
    before = market.copy()
    spread = level_spread(market, "bond_spread")
    out = run(market, spread, P1, source="bloomberg")
    pd.testing.assert_frame_equal(market, before)  # the caller's frame gets no new column
    assert "bond_spread" not in market.columns
    assert out.attrs["spread_source"] == "bloomberg"
    assert out.attrs["spread_start"] == pytest.approx(float(spread.asof(pd.Timestamp(P1[0]))))
    assert out.attrs["spread_end"] == pytest.approx(float(spread.asof(pd.Timestamp(P1[1]))))
    assert out.index[0] >= pd.Timestamp(P1[0])
    assert out.index[-1] <= pd.Timestamp(P1[1])


def test_nan_days_inside_period_are_dropped_and_printed(capsys):
    market = make_market(end="2020-06-30")
    spread = level_spread(market, "bond_spread")
    gaps = [pd.Timestamp("2020-01-15"), pd.Timestamp("2020-02-03")]
    spread.loc[gaps] = np.nan
    out = run(market, spread, P1, source="bloomberg")
    assert not any(day in out.index for day in gaps)
    in_period = market.loc[P1[0]:P1[1]]
    assert len(out) == len(in_period) - 2
    printed = capsys.readouterr().out
    assert ("bloomberg: 2 day(s) in 2020-01-02 to 2020-02-28 have no spread and are dropped "
            "(not forward-filled)") in printed


def test_nan_before_start_is_fine_and_not_reported(capsys):
    market = make_market(end="2020-06-30")
    spread = level_spread(market, "bond_spread")
    spread.loc[:"2020-02-28"] = np.nan  # no spread before P2 starts; these rows only feed the DV01 history
    out = run(market, spread, P2)
    assert out.index[0] >= pd.Timestamp(P2[0])
    assert out.index[-1] <= pd.Timestamp(P2[1])
    assert out.attrs["spread_start"] == pytest.approx(float(spread.asof(pd.Timestamp(P2[0]))))
    assert "dropped" not in capsys.readouterr().out


def test_spread_name_clash_and_missing_name_raise():
    market = make_market(end="2020-06-30")
    clash = level_spread(market, "tsy")  # the market already has a tsy column
    with pytest.raises(ValueError):
        run(market, clash, P1)
    unnamed = level_spread(market, "bond_spread")
    unnamed.name = None
    with pytest.raises(ValueError):
        run(market, unnamed, P1)


# ---- backtest_table -----------------------------------------------------------------------------------

def test_backtest_table_rows_columns_and_anchors():
    market = make_market(end="2020-06-30")
    spread = level_spread(market, "bond_spread")
    p1, p2 = run(market, spread, P1), run(market, spread, P2)
    b1 = run(market, spread, P1, source="bloomberg")
    b2 = run(market, spread, P2, source="bloomberg")
    results = {"proxy": {"P1": p1, "P2": p2}, "bloomberg": {"P1": b1, "P2": b2}}
    reported = {"P1": {"hedged_return": 0.02, "variance_cut": 0.5}, "P2": {"hedged_return": -0.01, "variance_cut": 0.1}}
    anchors = {"P1": "2020-01-02", "P2": "2020-02-21"}

    table = bt.backtest_table(results, reported, anchors)

    assert table.index.name == "period"
    assert len(table) == 4  # one row per (source, period)
    assert list(table.columns) == [
        "spread_source", "anchor_date",
        "hedged_return_ours", "hedged_return_team", "variance_cut_ours", "variance_cut_team",
        *bt.EXTRA_METRICS, "spread_start_bp", "spread_end_bp",
    ]
    proxy = table[table["spread_source"] == "proxy"]
    assert list(proxy.index) == ["P1", "P2"]
    assert proxy.loc["P1", "anchor_date"] == "2020-01-02"
    assert proxy.loc["P2", "anchor_date"] == "2020-02-21"
    bbg = table[table["spread_source"] == "bloomberg"]
    assert all(pd.isna(v) for v in bbg["anchor_date"])  # anchors apply to the proxy source only
    assert proxy.loc["P1", "hedged_return_team"] == 0.02
    assert proxy.loc["P2", "variance_cut_team"] == 0.1
    eff = hedge_effectiveness(p1)
    assert proxy.loc["P1", "hedged_return_ours"] == pytest.approx(eff["hedged_return"])
    assert proxy.loc["P1", "carry"] == pytest.approx(eff["carry"])
    assert proxy.loc["P1", "spread_start_bp"] == pytest.approx(float(spread.asof(pd.Timestamp(P1[0]))) * 10_000)
    assert proxy.loc["P1", "spread_end_bp"] == pytest.approx(float(spread.asof(pd.Timestamp(P1[1]))) * 10_000)


def test_backtest_table_period_without_reported_numbers_is_nan():
    market = make_market(end="2020-06-30")
    spread = level_spread(market, "bond_spread")
    results = {"proxy": {"P1": run(market, spread, P1), "P2": run(market, spread, P2)}}
    table = bt.backtest_table(results, {"P1": {"hedged_return": 0.02}})  # P2 is not in the reported numbers
    assert table.loc["P1", "hedged_return_team"] == 0.02
    assert pd.isna(table.loc["P2", "hedged_return_team"])
    assert pd.isna(table.loc["P2", "hedged_return_ours"])  # only listed metrics get an _ours value
    assert table.loc["P2", "carry"] == pytest.approx(hedge_effectiveness(results["proxy"]["P2"])["carry"])


def test_backtest_table_unknown_metric_raises():
    market = make_market(end="2020-06-30")
    spread = level_spread(market, "bond_spread")
    results = {"proxy": {"P1": run(market, spread, P1)}}
    with pytest.raises(ValueError, match="unknown metric 'hedged_retrun'"):
        bt.backtest_table(results, {"P1": {"hedged_retrun": 0.02}})


# ---- load_team_numbers --------------------------------------------------------------------------------

def made_up_doc():
    """A team numbers document with made-up values."""
    return {
        "description": "made-up test numbers",
        "periods": {"Q1": {"start": "2020-01-02", "end": "2020-03-31", "anchor_date": "2020-01-02",
                           "anchor_spread": 0.0200}},
        "reported": {"Q1": {"hedged_return": 0.011, "variance_cut": 0.3}},
    }


def write_json(path, doc):
    """Write `doc` as JSON, or the text itself if it is a string."""
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


def test_load_team_numbers_reads_file(tmp_path):
    path = write_json(tmp_path / "anchors.json", made_up_doc())
    periods, reported, is_placeholder = bt.load_team_numbers(path)
    assert is_placeholder is False
    assert periods == {"Q1": ("2020-01-02", "2020-03-31", "2020-01-02", 0.02)}
    assert reported == {"Q1": {"hedged_return": 0.011, "variance_cut": 0.3}}


def test_load_team_numbers_missing_file_gives_placeholder(tmp_path):
    periods, reported, is_placeholder = bt.load_team_numbers(tmp_path / "nope.json")
    assert is_placeholder is True
    assert reported == {}
    assert set(periods) == {"2022", "Jan-Jun 2020", "March 2020"}
    assert periods == bt.PLACEHOLDER_PERIODS
    assert all(spec[3] == 0.0100 for spec in periods.values())
    periods["2022"] = None  # the returned dict is a copy; the constant is not changed
    assert bt.PLACEHOLDER_PERIODS["2022"] is not None


@pytest.mark.parametrize("doc, message", [
    ("{not json", "not valid JSON"),
    ({"periods": {}, "reported": {}}, "needs a 'description'"),
    ({"description": "x", "periods": {"Q1": {"start": "2020-01-02", "end": "2020-03-31",
                                             "anchor_date": "2020-01-02"}}, "reported": {}},
     "missing \\['anchor_spread'\\]"),
    ({"description": "x", "periods": {"Q1": {"start": "2020-01-02", "end": "2020-03-31",
                                             "anchor_date": "2020-13-45", "anchor_spread": 0.02}},
      "reported": {}}, "period 'Q1' anchor_date must be a valid yyyy-mm-dd"),  # message now names the field
    ({"description": "x", "periods": {"Q1": {"start": "2020-01-02", "end": "2020-03-31",
                                             "anchor_date": "2020-01-02", "anchor_spread": True}},
      "reported": {}}, "finite number"),
    ({"description": "x", "periods": {}, "reported": {"Q1": {"hedged_return": float("nan")}}}, "finite number"),
    ({"description": "x", "periods": {"Q1": {"start": "2020", "end": "2020-03-31",
                                             "anchor_date": "2020-01-02", "anchor_spread": 0.02}},
      "reported": {}}, "period 'Q1' start must be"),
    ({"description": "x", "periods": {"Q1": {"start": "2020-01-02", "end": None,
                                             "anchor_date": "2020-01-02", "anchor_spread": 0.02}},
      "reported": {}}, "period 'Q1' end must be"),
    ({"description": "x", "periods": {"Q1": {"start": "2020-01-02", "end": "2020-03-31",
                                             "anchor_date": "None", "anchor_spread": 0.02}},
      "reported": {}}, "period 'Q1' anchor_date must be"),
    ({"description": "x", "periods": {"Q1": {"start": "2020-04-01", "end": "2020-03-31",
                                             "anchor_date": "2020-01-02", "anchor_spread": 0.02}},
      "reported": {}}, "starts 2020-04-01 after it ends 2020-03-31"),
])
def test_load_team_numbers_bad_file_raises(tmp_path, doc, message):
    path = write_json(tmp_path / "anchors.json", doc)
    with pytest.raises(ValueError, match=message):
        bt.load_team_numbers(path)


# ---- compare_sources ----------------------------------------------------------------------------------

def test_compare_sources_changes_team_and_changes_most():
    market = make_market(end="2020-06-30")
    base = level_spread(market, "bond_spread")
    p1, p2 = run(market, base, P1), run(market, base, P2)
    b1 = run(market, base, P1, source="bloomberg")  # same spread as the proxy: no change
    ramp = base + pd.Series(np.linspace(0, 0.01, len(market)), index=market.index)  # widening: changes P2
    b2 = run(market, ramp.rename("bond_spread"), P2, source="bloomberg")

    proxy = {"P1": p1, "P2": p2, "P3": p1}  # P3 is only in the proxy results and must be left out
    bloomberg = {"P1": b1, "P2": b2}
    reported = {"P1": {"hedged_return": 0.02}}

    table = bt.compare_sources(proxy, bloomberg, reported)

    assert table.index.name == "period"
    assert list(table.index) == ["P1", "P2"]
    for m in bt.METRICS:
        for col in (f"{m}_proxy", f"{m}_bloomberg", f"{m}_team", f"{m}_change"):
            assert col in table.columns
    assert list(table.columns)[-1] == "changes_most"

    change_cols = [f"{m}_change" for m in bt.METRICS]
    assert np.allclose(table.loc["P1", change_cols].astype(float), 0.0, equal_nan=True)
    assert table.loc["P2", "hedged_return_change"] == pytest.approx(
        table.loc["P2", "hedged_return_bloomberg"] - table.loc["P2", "hedged_return_proxy"])
    assert table.loc["P2", "hedged_return_change"] != 0
    assert table.loc["P1", "hedged_return_proxy"] == pytest.approx(hedge_effectiveness(p1)["hedged_return"])
    assert table.loc["P1", "hedged_return_team"] == 0.02
    assert pd.isna(table.loc["P1", "variance_cut_team"])  # not reported
    assert pd.isna(table.loc["P2", "hedged_return_team"])  # period not reported
    assert table["changes_most"].dtype == bool
    assert table["changes_most"].tolist() == [False, True]


def test_compare_sources_changes_most_ties_go_to_first_period():
    market = make_market(end="2020-06-30")
    base = level_spread(market, "bond_spread")
    p1, p2 = run(market, base, P1), run(market, base, P2)
    same = {"P1": run(market, base, P1, source="bloomberg"), "P2": run(market, base, P2, source="bloomberg")}
    table = bt.compare_sources({"P1": p1, "P2": p2}, same, {})
    assert table["changes_most"].tolist() == [True, False]


# ---- run_period: start or end day dropped for a NaN spread --------------------------------------------

def test_dropped_start_day_gives_nan_spread_start_and_prints(capsys):
    market = make_market(end="2020-06-30")
    spread = level_spread(market, "bond_spread")
    spread.loc["2020-01-02"] = np.nan  # the first day of P1 has no spread
    out = run(market, spread, P1, source="bloomberg")
    assert np.isnan(out.attrs["spread_start"])  # not the value of an earlier day
    assert out.attrs["spread_end"] == pytest.approx(float(spread.asof(pd.Timestamp(P1[1]))))
    printed = capsys.readouterr().out
    assert "bloomberg: 1 day(s) in 2020-01-02 to 2020-02-28 have no spread and are dropped" in printed
    assert "bloomberg: the period start 2020-01-02 has no spread row, so spread_start is NaN" in printed


def test_dropped_end_day_gives_nan_spread_end_and_prints(capsys):
    market = make_market(end="2020-06-30")
    spread = level_spread(market, "bond_spread")
    spread.loc["2020-02-28"] = np.nan  # the last day of P1 has no spread
    out = run(market, spread, P1, source="bloomberg")
    assert np.isnan(out.attrs["spread_end"])  # not the value of the day before
    assert out.attrs["spread_start"] == pytest.approx(float(spread.asof(pd.Timestamp(P1[0]))))
    printed = capsys.readouterr().out
    assert "bloomberg: the period end 2020-02-28 has no spread row, so spread_end is NaN" in printed


# ---- package exports ----------------------------------------------------------------------------------

def test_package_reexports_backtest_and_bloomberg_names():
    import sim

    expected = {
        "anchored_spread", "run_period", "backtest_table", "compare_sources", "load_team_numbers", "METRICS",
        "EXTRA_METRICS", "PLACEHOLDER_PERIODS", "load_bond_data", "resolve_spread_source", "align_to_market",
        "curve_spread", "accrued_interest", "clean_price", "price_check", "credit_compare",
        "format_bloomberg_export", "check_curve", "curve_columns",
    }
    assert expected <= set(sim.__all__)
    for name in sim.__all__:
        assert hasattr(sim, name), name
