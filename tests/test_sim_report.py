"""Tests for sim.report: P&L statistics, the P&L by source and the charts.

All data is synthetic: no FRED or Yahoo calls are made. Charts use the Agg backend and go to a tmp dir.
"""

import matplotlib

matplotlib.use("Agg")  # no window; must be set before sim imports pyplot

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from bonds.bond import Bond
from sim.engine import HedgeConfig, HedgeSimulation
from sim.portfolio import Position, SimPortfolio
from sim.report import hedge_effectiveness, pnl_sources, stats_table, summarize

SPREAD = "SPREAD"
SPREAD2 = "SPREAD2"


def make_market(n=130, start="2024-01-02", seed=0):
    """Synthetic market data on business days with the futures price moving -dv01 per bp of tsy."""
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    d_y = rng.normal(0, 0.0005, n)  # ~5bp a day
    d_y[0] = 0
    tsy = 0.04 + np.cumsum(d_y)
    spread = 0.01 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    spread2 = 0.015 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    fut = 110 - np.cumsum(d_y) * 10_000 * 80 / 1_000  # DV01 of $80 per contract
    return pd.DataFrame({"tsy": tsy, SPREAD: spread, SPREAD2: spread2, "rf": 0.05, "fut": fut}, index=idx)


@pytest.fixture(scope="module")
def market():
    return make_market()


@pytest.fixture(scope="module")
def out(market):
    bond = Bond("Test Corp", 0.045, "2032-06-15", face=1_000_000)
    return HedgeSimulation(SimPortfolio([Position(bond, SPREAD)]), market).run()


@pytest.fixture(scope="module")
def out_two(market):
    a = Position(Bond("Test Corp", 0.045, "2032-06-15", face=1_000_000), SPREAD)
    b = Position(Bond("Other Corp", 0.06, "2029-06-15", face=1_000_000), SPREAD2)
    return HedgeSimulation(SimPortfolio([a, b]), market).run()


@pytest.fixture(autouse=True)
def close_figures():
    """Close any figure a test leaves open, so tests do not affect each other."""
    yield
    plt.close("all")


class TestStatsTable:
    def test_rows_and_columns(self, out):
        table = stats_table(out)
        assert list(table.index) == ["unhedged", "hedged"]
        assert list(table.columns) == ["total P&L ($)", "daily P&L std ($)", "worst day ($)",
                                       "max drawdown ($)", "Sharpe ratio"]

    def test_total_pnl_is_last_cumulative_value(self, out):
        table = stats_table(out)
        assert table.loc["unhedged", "total P&L ($)"] == pytest.approx(out.unhedged.iloc[-1])
        assert table.loc["hedged", "total P&L ($)"] == pytest.approx(out.hedged.iloc[-1])

    def test_daily_std_and_worst_day(self, out):
        # The first day is measured from a 0 start, so it is one of the daily values.
        table = stats_table(out)
        daily = pd.Series(np.diff(np.r_[0.0, out.hedged.to_numpy()]))
        assert len(daily) == len(out)
        assert table.loc["hedged", "daily P&L std ($)"] == pytest.approx(daily.std())
        assert table.loc["hedged", "worst day ($)"] == pytest.approx(daily.min())
        assert daily.iloc[0] == pytest.approx(out.hedged.iloc[0])  # the first day's P&L, cost included

    def test_max_drawdown_is_not_positive(self, out):
        table = stats_table(out)
        assert (table["max drawdown ($)"] <= 0).all()

    def test_sharpe_is_finite(self, out):
        assert np.isfinite(stats_table(out)["Sharpe ratio"]).all()


class TestPnlSources:
    def test_totals_match_cumulative_pnl(self, out):
        table = pnl_sources(out)
        assert table.loc["total", "unhedged"] == pytest.approx(out.unhedged.iloc[-1])
        assert table.loc["total", "hedged"] == pytest.approx(out.hedged.iloc[-1])

    def test_rows_and_columns(self, out):
        table = pnl_sources(out)
        assert list(table.index) == ["carry and time", "rate moves", "spread moves", "costs", "total"]
        assert list(table.columns) == ["unhedged", "hedged"]

    def test_unhedged_has_no_costs(self, out):
        assert pnl_sources(out).loc["costs", "unhedged"] == 0

    def test_shared_rows_match(self, out):
        table = pnl_sources(out)
        for row in ["carry and time", "spread moves"]:
            assert table.loc[row, "unhedged"] == table.loc[row, "hedged"]

    def test_two_bond_portfolio_totals(self, out_two):
        table = pnl_sources(out_two)
        assert table.loc["total", "hedged"] == pytest.approx(out_two.hedged.iloc[-1])


def hand_frame(**overrides):
    """Four-day result with hand-computed answers (see TestHedgeEffectiveness).

    time_pnl and rate_pnl and spread_pnl sum to bond_pnl each day; the hedged column
    is the sum of the four hedged pieces.
    """
    data = dict(
        value=[1000.0] * 4,
        carry=[0.0, 10.0, 0.0, 0.0],
        time_pnl=[0.0, 0.0, 5.0, 0.0],
        rate_pnl=[0.0, -20.0, 10.0, 0.0],
        spread_pnl=[0.0, -5.0, 0.0, 5.0],
        fut_pnl=[0.0, 15.0, -8.0, 0.0],
        cost=[0.0, 0.0, 2.0, 0.0],
        contracts_short=[0, 3, 3, 0],
    )
    data.update(overrides)
    df = pd.DataFrame(data, index=pd.bdate_range("2024-01-02", periods=4))
    df["bond_pnl"] = df.time_pnl + df.rate_pnl + df.spread_pnl
    df["unhedged"] = (df.bond_pnl + df.carry).cumsum()
    df["hedged"] = (df.bond_pnl + df.carry + df.fut_pnl - df.cost).cumsum()
    return df


class TestHedgeEffectiveness:
    """Expected values by hand, from hand_frame():

    unhedged cumulative [0, -15, 0, 5], hedged cumulative [0, 0, 5, 10]. The first day is
    measured from a 0 start, so the daily values are unhedged [0, -15, 15, 5] (variance 625/4)
    and hedged [0, 0, 5, 5] (variance 25/3), so variance_cut = 1 - 4/75 = 71/75.
    Rate + futures after row 0: [-5, 2, 0]; rate after row 0: [-20, 10, 0] (variance 700/3),
    so yield_variance_removed = 1 - 39/700 (unchanged: the rate variances skip row 0).
    """

    def test_index_names(self):
        result = hedge_effectiveness(hand_frame())
        assert list(result.index) == [
            "start_value", "unhedged_return", "hedged_return", "variance_cut", "carry", "yield_effect",
            "spread_effect", "futures_pnl", "cost", "futures_offset", "yield_variance_removed",
            "max_drawdown_unhedged", "max_drawdown_hedged", "contracts_at_start",
        ]

    def test_returns(self):
        result = hedge_effectiveness(hand_frame())
        assert result["start_value"] == 1000.0
        assert result["unhedged_return"] == pytest.approx(0.005)
        assert result["hedged_return"] == pytest.approx(0.01)

    def test_variance_cut(self):
        assert hedge_effectiveness(hand_frame())["variance_cut"] == pytest.approx(71 / 75)

    def test_first_day_cost_is_in_variance_and_drawdown(self):
        # Opening cost of 3 on day 0: hedged cumulative [-3, -3, 2, 7], so daily hedged (with the
        # 0 start) is [-3, 0, 5, 5]. Mean 7/4, sum of squared deviations 46.75, variance 46.75 / 3 = 187/12.
        # Unhedged is unchanged (variance 625/4), so variance_cut = 1 - (187/12) / (625/4).
        result = hedge_effectiveness(hand_frame(cost=[3.0, 0.0, 2.0, 0.0]))
        assert result["variance_cut"] == pytest.approx(1 - (187 / 12) / (625 / 4))
        # Peak starts at 0, so the first-day loss to -3 is a drawdown of 3.
        assert result["max_drawdown_hedged"] == pytest.approx(-3.0)

    def test_no_leverage_keys_without_financing(self):
        result = hedge_effectiveness(hand_frame())
        assert not any(key in result.index for key in ("nav", "financing", "hedged_return_on_nav"))

    def test_leverage_keys_with_financing(self):
        # Interest of 2 on day 1 and 1 on day 3 (financing column, positive = paid), NAV 500.
        df = hand_frame()
        fin = pd.Series([0.0, 2.0, 0.0, 1.0], index=df.index)
        df["financing"] = fin
        df["unhedged"] = df.unhedged - fin.cumsum()
        df["hedged"] = df.hedged - fin.cumsum()
        df["hedged_financing"] = -fin.cumsum()
        df.attrs = {"nav": 500.0, "leverage": 2.0, "loan": 500.0}
        result = hedge_effectiveness(df)
        assert result["nav"] == 500.0
        assert result["financing"] == pytest.approx(3.0)
        assert result["unhedged_return_on_nav"] == pytest.approx((5.0 - 3.0) / 500.0)  # 2 / 500
        assert result["hedged_return_on_nav"] == pytest.approx((10.0 - 3.0) / 500.0)  # 7 / 500
        assert result["hedged_return"] == pytest.approx(7.0 / 1000.0)  # the start is still the bond value

    def test_pnl_sources(self):
        result = hedge_effectiveness(hand_frame())
        assert result["carry"] == pytest.approx(15.0)  # coupon 10 plus time 5
        assert result["yield_effect"] == pytest.approx(-10.0)
        assert result["spread_effect"] == pytest.approx(0.0)
        assert result["futures_pnl"] == pytest.approx(7.0)
        assert result["cost"] == pytest.approx(2.0)

    def test_futures_offset(self):
        # -futures / yield = -7 / -10
        assert hedge_effectiveness(hand_frame())["futures_offset"] == pytest.approx(0.7)

    def test_yield_variance_removed(self):
        assert hedge_effectiveness(hand_frame())["yield_variance_removed"] == pytest.approx(661 / 700)

    def test_max_drawdowns(self):
        result = hedge_effectiveness(hand_frame())
        assert result["max_drawdown_unhedged"] == pytest.approx(-15.0)  # peak 0 to trough -15
        assert result["max_drawdown_hedged"] == pytest.approx(0.0)  # hedged never falls below a peak here

    def test_contracts_at_start_is_first_nonzero(self):
        assert hedge_effectiveness(hand_frame())["contracts_at_start"] == 3.0

    def test_never_hedged_gives_zero_contracts(self):
        result = hedge_effectiveness(hand_frame(contracts_short=[0, 0, 0, 0]))
        assert result["contracts_at_start"] == 0.0

    def test_zero_yield_effect_gives_nan_offset(self):
        result = hedge_effectiveness(hand_frame(rate_pnl=[0.0, 0.0, 0.0, 0.0], time_pnl=[0.0] * 4,
                                                spread_pnl=[0.0] * 4))
        assert np.isnan(result["futures_offset"])

    def test_zero_rate_variance_gives_nan_yield_variance_removed(self):
        result = hedge_effectiveness(hand_frame(rate_pnl=[0.0, 0.0, 0.0, 0.0], time_pnl=[0.0] * 4,
                                                spread_pnl=[0.0] * 4))
        assert np.isnan(result["yield_variance_removed"])

    def test_real_run_has_finite_values(self, out):
        result = hedge_effectiveness(out)
        assert np.isfinite(result.drop(["futures_offset", "yield_variance_removed"])).all()
        assert result["max_drawdown_unhedged"] <= 0 and result["max_drawdown_hedged"] <= 0


class TestSummarize:
    def test_writes_charts_and_prints_stats(self, out, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(plt, "show", lambda: None)
        summarize(out, "Test Corp 4.5% 2032", tmp_path, show=False)
        assert (tmp_path / "pnl.png").exists() and (tmp_path / "pnl_breakdown.png").exists()
        printed = capsys.readouterr().out
        assert "Sharpe ratio" in printed
        assert "Total P&L by source" in printed
        assert "Futures roll days" in printed
        assert "Ending portfolio value, hedged" in printed

    def test_show_false_does_not_open_charts(self, out, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(plt, "show", lambda: calls.append(1))
        summarize(out, "Test", tmp_path, show=False)
        assert calls == []

    def test_show_true_opens_charts_once(self, out, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(plt, "show", lambda: calls.append(1))
        summarize(out, "Test", tmp_path, show=True)
        assert calls == [1]

    def test_creates_missing_output_dir(self, out, tmp_path):
        target = tmp_path / "new" / "nested"
        summarize(out, "Test", target, show=False)
        assert (target / "pnl.png").exists()

    def test_closes_its_figures(self, out, tmp_path):
        before = plt.get_fignums()
        summarize(out, "Test", tmp_path, show=False)
        assert plt.get_fignums() == before

    def test_title_in_chart(self, out, tmp_path, monkeypatch):
        titles = []
        real_savefig = plt.Figure.savefig

        def spy(self, *args, **kwargs):
            titles.append([ax.get_title() for ax in self.axes])
            return real_savefig(self, *args, **kwargs)

        monkeypatch.setattr(plt.Figure, "savefig", spy)
        summarize(out, "My Title", tmp_path, show=False)
        assert titles[0] == ["My Title: portfolio value, 2024-01-02 to " + out.index[-1].strftime("%Y-%m-%d")]
        assert titles[1] == ["My Title: hedged P&L by source"]

    def test_multi_position_output(self, out_two, tmp_path):
        summarize(out_two, "Portfolio", tmp_path, show=False)
        assert (tmp_path / "pnl.png").exists() and (tmp_path / "pnl_breakdown.png").exists()


def levered_frame():
    """hand_frame() with made-up financing (interest 2 on day 1, 1 on day 3) on a NAV of 500.

    Adds the hedged_* cumulative columns pnl_sources() reads. Financing is a cost, so it is
    subtracted from both cumulative P&L columns, as the engine does.
    """
    df = hand_frame()
    fin = pd.Series([0.0, 2.0, 0.0, 1.0], index=df.index)
    df["financing"] = fin
    df["unhedged"] = df.unhedged - fin.cumsum()
    df["hedged"] = df.hedged - fin.cumsum()
    df["hedged_financing"] = -fin.cumsum()
    df["hedged_carry"] = (df.carry + df.time_pnl).cumsum()
    df["hedged_rate"] = (df.rate_pnl + df.fut_pnl).cumsum()
    df["hedged_spread"] = df.spread_pnl.cumsum()
    df["hedged_cost"] = -df.cost.cumsum()
    df.attrs = {"nav": 500.0, "leverage": 2.0, "loan": 500.0}
    return df


class TestLeverage:
    def test_pnl_sources_has_financing_line_and_totals_match(self):
        df = levered_frame()
        table = pnl_sources(df)
        assert list(table.index) == ["carry and time", "rate moves", "spread moves", "costs", "financing", "total"]
        assert table.loc["financing", "unhedged"] == pytest.approx(-3.0)
        assert table.loc["financing", "hedged"] == pytest.approx(-3.0)
        assert table.loc["total", "unhedged"] == pytest.approx(df.unhedged.iloc[-1])  # 15 - 10 + 0 - 3 = 2
        assert table.loc["total", "hedged"] == pytest.approx(df.hedged.iloc[-1])  # 7

    def test_levered_sharpe_is_close_to_unlevered_when_financed_at_rf(self):
        # Leverage financed at rf with no spread move: the levered excess return is leverage times
        # the unlevered one, so the Sharpe ratio is about the same. The 5% tolerance covers the
        # drift of the bond value against NAV over the period.
        flat_spread = make_market()
        flat_spread[SPREAD] = 0.01  # no spread moves, so only the rate moves
        bond = Bond("Test Corp", 0.045, "2032-06-15", face=1_000_000)
        portfolio = SimPortfolio([Position(bond, SPREAD)])
        unlevered = HedgeSimulation(portfolio, flat_spread).run()
        levered = HedgeSimulation(portfolio, flat_spread, HedgeConfig(leverage=2.0)).run()
        plain = stats_table(unlevered).loc["unhedged", "Sharpe ratio"]
        on_nav = stats_table(levered).loc["unhedged", "Sharpe ratio"]
        assert np.isfinite(plain) and np.isfinite(on_nav)
        assert on_nav == pytest.approx(plain, rel=0.05)

    def test_levered_sharpe_differs_from_gross_value_sharpe(self):
        # The levered Sharpe uses NAV, so it is not the bonds.valuation.sharpe_ratio on the gross value.
        from bonds.valuation import sharpe_ratio
        flat_spread = make_market()
        flat_spread[SPREAD] = 0.01
        bond = Bond("Test Corp", 0.045, "2032-06-15", face=1_000_000)
        levered = HedgeSimulation(SimPortfolio([Position(bond, SPREAD)]), flat_spread,
                                  HedgeConfig(leverage=2.0)).run()
        gross = sharpe_ratio(levered, "unhedged")  # financing counted again on the gross value
        assert stats_table(levered).loc["unhedged", "Sharpe ratio"] != pytest.approx(gross, rel=1e-6)

    def test_unlevered_pnl_sources_has_no_financing_line(self):
        df = levered_frame().drop(columns="financing")  # same frame, no financing column
        assert "financing" not in pnl_sources(df).index

    def test_summarize_with_financing_prints_nav_and_plots_financing(self, tmp_path, capsys, monkeypatch):
        # Real unlevered run with a zero financing column added: the chart and print paths are the
        # ones a levered run takes, and zero interest keeps the numbers the same.
        bond = Bond("Test Corp", 0.045, "2032-06-15", face=1_000_000)
        base = HedgeSimulation(SimPortfolio([Position(bond, SPREAD)]), make_market()).run()
        base["financing"] = 0.0
        base["hedged_financing"] = 0.0
        base.attrs["nav"] = 500_000.0
        monkeypatch.setattr(plt, "show", lambda: None)
        summarize(base, "Levered", tmp_path, show=False)
        printed = capsys.readouterr().out
        assert "NAV (equity): $500,000.00" in printed
        assert "Return on NAV, hedged:" in printed
        assert (tmp_path / "pnl_breakdown.png").exists()
