"""Tests for sim.engine: the hedge simulation of a bond portfolio, checked against the frozen copy tests/legacy_sim_v1.py.

All data is synthetic, except the last test, which reads the cached market file if it exists.
No FRED or Yahoo calls are made.
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; must be set before sim imports pyplot

import numpy as np
import pandas as pd
import pytest

from bonds.bond import Bond
from bonds.tenor import years_between
from sim import engine
from sim.curve import CURVE_TENORS
from sim.futures import ZF, ZN, contracts_to_short, futures_dv01
from sim.market import load_market_data
from sim.engine import HedgeConfig, HedgeSimulation
from sim.portfolio import Position, SimPortfolio

ROOT = Path(__file__).resolve().parents[1]
SPREAD = "SPREAD"  # spread series id of the main test bond; the synthetic market has a column with this name
SPREAD2 = "SPREAD2"  # a second spread series, for the multi-position tests
POINT_VALUE = ZF.point_value

# Fixed test bond. Coupons fall on Jun 15 and Dec 15; $1M face is large enough for whole futures contracts.
TEST_BOND = Bond("Test Corp", 0.045, "2032-06-15", face=1_000_000)
OTHER_BOND = Bond("Other Corp", 0.06, "2029-06-15", face=1_000_000)


def _load_old_script():
    """Load the frozen pre-refactor script (tests/legacy_sim_v1.py), to compare the engine's output with it."""
    spec = importlib.util.spec_from_file_location("sim_script", ROOT / "tests" / "legacy_sim_v1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD = _load_old_script()


def make_market(n=130, start="2024-01-02", seed=0, flat=False):
    """Synthetic market data on business days with the futures price moving -dv01 per bp of tsy."""
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    d_y = np.zeros(n) if flat else rng.normal(0, 0.0005, n)  # ~5bp a day
    d_y[0] = 0
    tsy = 0.04 + np.cumsum(d_y)
    spread = np.full(n, 0.01) if flat else 0.01 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    spread2 = 0.015 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    fut = 110 - np.cumsum(d_y) * 10_000 * 80 / POINT_VALUE  # DV01 of $80 per contract
    return pd.DataFrame({"tsy": tsy, SPREAD: spread, SPREAD2: spread2, "rf": 0.05, "fut": fut}, index=idx)


def make_ramp_dv01_market(n=130, start="2024-01-02"):
    """make_market with the futures DV01 rising linearly from 60 to 100 over the sample."""
    m = make_market(n=n, start=start)
    dv = np.linspace(60, 100, n)
    d_y = m.tsy.diff().fillna(0).to_numpy()
    m["fut"] = 110 - np.cumsum(d_y * dv * 10)  # 10 = 10_000 bp per unit yield / 1_000 $ per point
    return m


def drop_new_columns(out):
    """Drop the columns the old script does not have, after checking that hedge_dv01 is the bond DV01 (no beta)."""
    np.testing.assert_array_equal(out["hedge_dv01"].to_numpy(), out["bond_dv01"].to_numpy())  # beta is 1: no change
    return out.drop(columns=["treasury", "hedge_dv01"])


def single(bond=TEST_BOND, spread=SPREAD):
    """A portfolio of one bond."""
    return SimPortfolio([Position(bond, spread)])


def run(market, portfolio=None, config=None):
    """Run the hedge simulation on `market`; the default portfolio is the test bond."""
    return HedgeSimulation(portfolio or single(), market, config).run()


@pytest.fixture(scope="module")
def market():
    return make_market()


@pytest.fixture(scope="module")
def out(market):
    return run(market)


@pytest.fixture(scope="module")
def rf_market():
    """make_market with a moving financing rate, so a wrong-day rate shows up in the numbers."""
    m = make_market()
    m["rf"] = 0.04 + np.linspace(0, 0.01, len(m)) + 0.002 * np.sin(np.arange(len(m)))
    return m


class TestHedgeConfig:
    def test_defaults_match_old_script(self):
        cfg = HedgeConfig()
        assert cfg.futures is ZF
        assert (cfg.rebalance_every, cfg.cost_per_contract, cfg.dv01_window) == (
            OLD.REBALANCE_EVERY, OLD.COST_PER_CONTRACT, 60)

    def test_rolls_are_charged_by_default(self):
        assert HedgeConfig().charge_rolls is True

    @pytest.mark.parametrize("kwargs, match", [
        ({"rebalance_every": 0}, "rebalance_every"),
        ({"cost_per_contract": -1.0}, "cost_per_contract"),
        ({"dv01_window": 1}, "dv01_window"),
        ({"rebalance_every": True}, "rebalance_every"),  # bool is an int in Python
        ({"dv01_window": True}, "dv01_window"),
        ({"rebalance_every": 21.0}, "rebalance_every"),  # a float is not a whole number of days
        ({"cost_per_contract": float("nan")}, "cost_per_contract"),
        ({"cost_per_contract": float("inf")}, "cost_per_contract"),
        ({"futures": "ZF=F"}, "futures"),
        ({"leverage": "2"}, "leverage"),  # a string is a ValueError, not a TypeError from math.isfinite
        ({"leverage": True}, "leverage"),  # bool is an int in Python
        ({"leverage": float("nan")}, "leverage"),
        ({"financing_spread": "0.005"}, "financing_spread"),
        ({"financing_spread": True}, "financing_spread"),
        ({"financing_spread": float("inf")}, "financing_spread"),
    ])
    def test_bad_settings_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            HedgeConfig(**kwargs)

    def test_good_leverage_and_financing_spread_pass(self):
        cfg = HedgeConfig(leverage=np.float64(2.0), financing_spread=0.005)
        assert cfg.leverage == 2.0 and cfg.financing_spread == 0.005

    def test_good_settings_pass(self):
        cfg = HedgeConfig(rebalance_every=np.int64(5), dv01_window=30, cost_per_contract=0.0, futures=ZN)
        assert cfg.futures is ZN and cfg.cost_per_contract == 0.0


class TestHedgeSimulationInputs:
    def test_empty_portfolio_raises(self, market):
        with pytest.raises(ValueError, match="no positions"):
            HedgeSimulation(SimPortfolio(), market)

    def test_missing_spread_column_raises(self, market):
        with pytest.raises(ValueError, match="no column"):
            HedgeSimulation(single(spread="MISSING"), market)

    def test_missing_treasury_column_raises(self, market):
        with pytest.raises(ValueError, match="no column"):
            HedgeSimulation(single(), market.drop(columns=["tsy"]))


class TestMarketIndexChecks:
    def test_non_date_index_raises(self, market):
        with pytest.raises(ValueError, match="indexed by date"):
            HedgeSimulation(single(), market.reset_index(drop=True))

    def test_duplicate_dates_raise(self, market):
        dup = pd.concat([market.iloc[:5], market.iloc[4:]])  # the fifth day appears twice
        with pytest.raises(ValueError, match="duplicate dates"):
            HedgeSimulation(single(), dup)

    def test_decreasing_dates_raise(self, market):
        with pytest.raises(ValueError, match="increasing order"):
            HedgeSimulation(single(), market.iloc[::-1])


class TestNanChecks:
    """NaN inputs are errors, from the first reported day on, or on any day for tsy and fut."""

    def _nan_at(self, market, column, row):
        m = market.copy()
        m.iloc[row, m.columns.get_loc(column)] = np.nan
        return m

    def test_nan_in_tsy_before_start_raises(self, market):
        m = self._nan_at(market, "tsy", 10)  # the regression uses this row, so it must be clean
        with pytest.raises(ValueError, match=f"'tsy' is NaN on {market.index[10]:%Y-%m-%d}"):
            HedgeSimulation(single(), m).run(start=market.index[80])

    def test_nan_in_fut_before_start_raises(self, market):
        m = self._nan_at(market, "fut", 10)
        with pytest.raises(ValueError, match="'fut' is NaN"):
            HedgeSimulation(single(), m).run(start=market.index[80])

    def test_nan_in_spread_before_start_is_ignored(self, market):
        m = self._nan_at(market, SPREAD, 10)  # no reported day uses it
        out = HedgeSimulation(single(), m).run(start=market.index[80])
        assert out.index[0] == market.index[80]

    def test_nan_in_spread_from_start_raises(self, market):
        m = self._nan_at(market, SPREAD, 90)
        with pytest.raises(ValueError, match=f"'{SPREAD}' is NaN on {market.index[90]:%Y-%m-%d}"):
            HedgeSimulation(single(), m).run(start=market.index[80])

    def test_nan_in_rf_from_start_raises(self, market):
        m = self._nan_at(market, "rf", 90)
        with pytest.raises(ValueError, match="'rf' is NaN"):
            HedgeSimulation(single(), m).run()

    def test_nan_in_curve_from_start_raises(self, market):
        m = with_curve(market)
        m.iloc[90, m.columns.get_loc("curve_DGS5")] = np.nan
        with pytest.raises(ValueError, match="'curve_DGS5' is NaN"):
            HedgeSimulation(single(), m, HedgeConfig(curve_series=CURVE)).run()

    def test_clean_market_passes(self, market):
        assert len(HedgeSimulation(single(), market).run(start=market.index[80])) == len(market) - 80


class TestRunSim:
    def test_one_row_per_day(self, market, out):
        assert out.index.equals(market.index)

    def test_single_bond_has_only_the_base_columns(self, out):
        assert not any("[" in c for c in out.columns)
        assert list(out.columns) == [
            "value", "fut", "rf", "yield_", "treasury", "bond_dv01", "hedge_dv01", "contracts_short", "roll", "bond_pnl", "time_pnl",
            "rate_pnl", "spread_pnl", "carry", "fut_pnl", "cost", "unhedged", "hedged", "hedged_carry",
            "hedged_rate", "hedged_spread", "hedged_cost", "cash", "portfolio_value", "hedged_portfolio_value",
        ]

    def test_first_day_has_no_pnl(self, out):
        first = out.iloc[0]
        for col in ["bond_pnl", "time_pnl", "rate_pnl", "spread_pnl", "carry", "fut_pnl"]:
            assert first[col] == 0

    def test_bond_pnl_splits_into_time_rate_spread(self, out):
        parts = out.time_pnl + out.rate_pnl + out.spread_pnl
        assert parts.to_numpy() == pytest.approx(out.bond_pnl.to_numpy(), abs=1e-6)

    def test_bond_pnl_is_value_change(self, out):
        assert out.bond_pnl.iloc[1:].to_numpy() == pytest.approx(out.value.diff().iloc[1:].to_numpy(), abs=1e-6)

    def test_hedged_equals_sum_of_sources(self, out):
        parts = out.hedged_carry + out.hedged_rate + out.hedged_spread + out.hedged_cost
        assert parts.to_numpy() == pytest.approx(out.hedged.to_numpy(), abs=1e-6)

    def test_unhedged_is_bond_pnl_plus_carry(self, out):
        assert out.unhedged.iloc[-1] == pytest.approx((out.bond_pnl + out.carry).sum())

    def test_value_and_dv01_match_bond(self, market, out):
        date = market.index[10]
        y = market.tsy.iloc[10] + market[SPREAD].iloc[10]
        assert out.value.iloc[10] == pytest.approx(TEST_BOND.value(y, date))
        assert out.bond_dv01.iloc[10] == pytest.approx(TEST_BOND.dv01(y, date))

    def test_yield_is_treasury_plus_spread(self, market, out):
        assert out.yield_.to_numpy() == pytest.approx((market.tsy + market[SPREAD]).to_numpy())

    def test_no_position_before_first_dv01_estimate(self, market, out):
        first = market.index.get_loc(futures_dv01(market).first_valid_index())
        assert first > 0
        assert (out.contracts_short.iloc[:first] == 0).all() and out.contracts_short.iloc[first] > 0
        assert (out.cost.iloc[:first] == 0).all() and not out.fut_pnl.isna().any()

    def test_roll_before_first_estimate_gives_no_nan(self):
        m = make_market(n=130, start="2024-02-26")  # the Apr 1 roll is before the first DV01 estimate
        out = run(m)
        first = m.index.get_loc(futures_dv01(m).first_valid_index())
        assert m.index.get_loc(ZF.roll_dates(m.index)[0]) < first
        assert not out.fut_pnl.isna().any() and (out.fut_pnl.iloc[:first] == 0).all()

    def test_rebalances_only_on_schedule(self, market):
        # $50M face: the bond's DV01 moves enough that the contract count changes at many rebalances
        big = single(Bond("Test Corp", 0.045, "2032-06-15", face=50_000_000))
        out = run(market, big)
        first = market.index.get_loc(futures_dv01(market).first_valid_index())
        changes = out.contracts_short.diff().fillna(out.contracts_short.iloc[0]) != 0
        positions = np.flatnonzero(changes.to_numpy())
        assert len(positions) >= 3  # enough changes for the check below to mean something
        assert positions[0] == first  # the first rebalance is the first day with an estimate
        assert all((p - first) % HedgeConfig().rebalance_every == 0 for p in positions)  # every change on a scheduled day

    def test_cost_matches_contracts_traded(self, market):
        out = run(market, config=HedgeConfig(charge_rolls=False))  # no roll cost, so cost is only the trades
        traded = out.contracts_short.diff().fillna(out.contracts_short.iloc[0]).abs()
        assert out.cost.to_numpy() == pytest.approx((traded * OLD.COST_PER_CONTRACT).to_numpy())

    def test_roll_day_charges_close_and_reopen(self, market):
        on = run(market)  # charge_rolls is on by default
        off = run(market, config=HedgeConfig(charge_rolls=False))
        roll = ZF.roll_dates(market.index)[0]
        i = market.index.get_loc(roll)
        held = on.contracts_short.iloc[i - 1]
        assert held > 0  # a short is open into the April roll
        assert on.loc[roll, "cost"] - off.loc[roll, "cost"] == pytest.approx(2 * held * HedgeConfig().cost_per_contract)
        assert off.loc[roll, "cost"] == pytest.approx(abs(on.contracts_short.iloc[i] - held) * HedgeConfig().cost_per_contract)

    def test_roll_that_is_a_rebalance_day_charges_the_real_trades(self, market):
        # rebalance every (roll row - first estimate row) days, so the April roll is also a scheduled rebalance
        roll = ZF.roll_dates(market.index)[0]
        i = market.index.get_loc(roll)
        first = market.index.get_loc(futures_dv01(market).first_valid_index())
        every = i - first
        assert every > 0  # the roll is after the first rebalance, so the schedule reaches it
        big = single(Bond("Test Corp", 0.045, "2032-06-15", face=50_000_000))  # large enough that the count changes
        on = run(market, big, HedgeConfig(rebalance_every=every))
        off = run(market, big, HedgeConfig(rebalance_every=every, charge_rolls=False))
        held, new = on.contracts_short.iloc[i - 1], on.contracts_short.iloc[i]
        # a real change, and a fall here (403 to 402), so the old formula 2 * |short| + |change| (807) differs
        # from the new one |short| + |new| (805); a rise would not separate them
        assert held > 0 and new != held
        c = HedgeConfig().cost_per_contract
        assert on.loc[roll, "cost"] == pytest.approx((abs(held) + abs(new)) * c)  # close the old, open the new
        assert off.loc[roll, "cost"] == pytest.approx(abs(new - held) * c)  # no roll: only the change is traded

    def test_roll_charge_only_on_roll_days(self, market):
        on = run(market)
        off = run(market, config=HedgeConfig(charge_rolls=False))
        extra = (on.cost - off.cost)
        assert (extra[~on.roll] == 0).all()  # every extra dollar falls on a roll day
        assert (extra[on.roll] > 0).any()

    def test_no_roll_charge_without_a_short(self):
        m = make_market(n=130, start="2024-02-26")  # the Apr 1 roll is before the first DV01 estimate
        on = run(m)
        off = run(m, config=HedgeConfig(charge_rolls=False))
        roll = ZF.roll_dates(m.index)[0]
        assert (on.loc[:roll, "contracts_short"] == 0).all()  # nothing held into the roll
        assert on.loc[roll, "cost"] == off.loc[roll, "cost"] == 0

    def test_close_out_on_roll_day_charges_once(self):
        m = make_market(n=130)  # 130 business days from 2024-01-02 end on the Jul 1 2024 roll
        roll = pd.Timestamp("2024-07-01")
        big = single(Bond("Short Corp", 0.05, "2024-07-01", face=50_000_000))  # matures on the roll day
        on = run(m, big)
        off = run(m, big, HedgeConfig(charge_rolls=False))
        i = m.index.get_loc(roll)
        held = on.contracts_short.iloc[i - 1]
        assert on.loc[roll, "roll"] and i == len(m.index) - 1  # a roll day, and the last day of the sample
        assert held > 0  # a short is open into it
        assert on.contracts_short.iloc[i] == 0  # closed that day
        assert on.loc[roll, "cost"] == pytest.approx(held * HedgeConfig().cost_per_contract)  # one close, not 3x
        assert on.loc[roll, "cost"] == off.loc[roll, "cost"]  # the roll charge is not added on the close-out day

    def test_hedge_ratio_is_dv01_neutral(self, out):
        first = out.contracts_short.ne(0).to_numpy().argmax()  # first day with a position
        assert out.contracts_short.iloc[first] == round(out.bond_dv01.iloc[first] / 80.0)

    def test_futures_pnl_uses_previous_position(self, market, out):
        i = out.contracts_short.ne(0).to_numpy().argmax() + 3  # a few days into the position
        d_fut = market.fut.iloc[i] - market.fut.iloc[i - 1]
        expected = -out.contracts_short.iloc[i - 1] * d_fut * POINT_VALUE
        assert out.fut_pnl.iloc[i] == pytest.approx(expected)

    def test_hedge_cuts_rate_risk(self, out):
        start = out.contracts_short.ne(0).to_numpy().argmax() + 1  # the hedge is on from here
        hedged_rate = out.hedged_rate.diff().iloc[start:]
        assert hedged_rate.std() < 0.2 * out.rate_pnl.iloc[start:].std()

    def test_roll_day_uses_yield_implied_futures_change(self, market, monkeypatch):
        monkeypatch.setattr(engine, "futures_dv01", lambda df, contract=ZF, window=60: pd.Series(80.0, index=df.index))
        jumped = market.copy()
        roll = ZF.roll_dates(jumped.index)[0]
        jumped.loc[roll:, "fut"] += 2.0  # contract gap at the roll
        base, bumped = run(market), run(jumped)
        assert bumped.loc[roll, "roll"]
        assert bumped.hedged.to_numpy() == pytest.approx(base.hedged.to_numpy(), abs=1e-6)

    def test_roll_jump_does_not_change_hedge_ratio(self, market):
        jumped = market.copy()
        roll = ZF.roll_dates(jumped.index)[0]
        jumped.loc[roll:, "fut"] += 2.0  # contract gap at the roll
        base, bumped = run(market), run(jumped)
        assert bumped.loc[roll, "roll"]
        assert bumped.contracts_short.to_numpy() == pytest.approx(base.contracts_short.to_numpy())

    def test_roll_day_uses_futures_dv01_of_that_day(self):
        m = make_ramp_dv01_market()
        roll = ZF.roll_dates(m.index)[0]
        m.loc[roll:, "fut"] += 2.0  # contract gap at the roll
        out = run(m)
        dv = futures_dv01(m)
        i = m.index.get_loc(roll)
        assert abs(dv.iloc[i] - dv.iloc[i - 1]) > 1e-6 * dv.iloc[i]  # the estimate moves that day, so the date matters
        d_bp = (m.tsy.iloc[i] - m.tsy.iloc[i - 1]) * 10_000
        assert out.loc[roll, "fut_pnl"] == pytest.approx(out.contracts_short.iloc[i - 1] * dv.iloc[i] * d_bp)

    def test_roll_with_nan_dv01_uses_last_estimate(self, market, monkeypatch):
        roll = ZF.roll_dates(market.index)[0]
        i = market.index.get_loc(roll)
        dv = pd.Series(80.0, index=market.index)
        dv.iloc[:60] = np.nan  # no estimate before the first full window
        dv.iloc[i] = np.nan  # no estimate on the roll day
        dv.iloc[i + 1:] = 100.0  # a later estimate must not be used on the roll day (no look-ahead)
        monkeypatch.setattr(engine, "futures_dv01", lambda df, contract=ZF, window=60: dv)
        out = run(market)
        d_bp = (market.tsy.iloc[i] - market.tsy.iloc[i - 1]) * 10_000
        assert out.loc[roll, "fut_pnl"] == pytest.approx(out.contracts_short.iloc[i - 1] * 80.0 * d_bp)
        assert not out[["fut_pnl", "cost", "hedged"]].isna().any().any()

    def test_nan_estimate_on_due_day_delays_rebalance(self, market, monkeypatch):
        dv = pd.Series(80.0, index=market.index)
        dv.iloc[:62] = np.nan  # no estimate before row 62, so row 62 is the first due day with one
        monkeypatch.setattr(engine, "futures_dv01", lambda df, contract=ZF, window=60: dv)
        out = run(market)
        assert (out.cost.iloc[:62] == 0).all() and (out.contracts_short.iloc[:62] == 0).all()
        assert out.cost.iloc[62] > 0 and out.contracts_short.iloc[62] > 0

    def test_coupon_cash_offsets_dirty_price_drop(self, out):
        coupon_day = out.index[out.index >= "2024-06-15"][0]
        coupon = TEST_BOND.coupon * TEST_BOND.face / TEST_BOND.freq
        assert out.loc[coupon_day, "carry"] == pytest.approx(coupon)
        assert out.loc[coupon_day, "time_pnl"] + out.loc[coupon_day, "carry"] == pytest.approx(
            out.time_pnl.iloc[1:6].mean() * 3, rel=0.5)  # Monday: about three ordinary days of pull
        assert out.unhedged.diff().idxmin() != coupon_day

    def test_carry_is_zero_off_coupon_dates(self, out):
        coupon_day = out.index[out.index >= "2024-06-15"][0]
        assert out.carry.drop(coupon_day).abs().max() == 0

    def test_weekend_coupon_booked_next_trading_day(self):
        m = make_market(n=80, start="2024-06-14")  # 06-15 is a Saturday, paid before 06-17
        out = run(m)
        assert out.carry.sum() == pytest.approx(TEST_BOND.coupon * TEST_BOND.face / TEST_BOND.freq)

    def test_portfolio_value_is_bond_plus_cash(self, out):
        assert out.portfolio_value.to_numpy() == pytest.approx((out.value + out.carry.cumsum()).to_numpy())
        assert (out.portfolio_value - out.portfolio_value.iloc[0]).to_numpy() == pytest.approx(
            out.unhedged.to_numpy())

    def test_hedged_portfolio_value_adds_hedged_pnl(self, out):
        # the opening trade's cost is paid on day one
        assert out.hedged_portfolio_value.iloc[0] == pytest.approx(out.portfolio_value.iloc[0] - out.cost.iloc[0])
        assert (out.hedged_portfolio_value - out.portfolio_value).to_numpy() == pytest.approx(
            (out.fut_pnl - out.cost).cumsum().to_numpy())

    def test_maturity_payment_counted_once(self):
        m = make_market(n=130, start="2024-01-02")
        maturity = m.index[100]  # a trading day inside the data
        out = run(m, single(Bond("Short Corp", 0.05, maturity, face=100_000)))
        assert (out.loc[maturity:, "value"] == 0).all()
        assert (out.loc[maturity:, "bond_dv01"] == 0).all()
        assert out.loc[maturity, "carry"] == pytest.approx(102_500)  # last coupon + principal
        assert out.carry.loc[maturity:].iloc[1:].sum() == 0
        assert out.portfolio_value.iloc[-1] == pytest.approx(out.carry.sum())

    def test_hedge_closed_at_maturity(self):
        m = make_market(n=130, start="2024-01-02")
        first = m.index.get_loc(futures_dv01(m).first_valid_index())
        pos = first + 41  # not a multiple of REBALANCE_EVERY after the first rebalance, so the close is unscheduled
        assert (pos - first) % HedgeConfig().rebalance_every != 0
        maturity = m.index[pos]
        # Face is large because the last rebalance is under a month before maturity, when the bond's DV01 is small.
        out = run(m, single(Bond("Short Corp", 0.05, maturity, face=100_000_000)))
        held = out.contracts_short.iloc[pos - 1]
        assert held > 0  # a position is open the day before maturity
        assert (out.loc[maturity:, "contracts_short"] == 0).all()
        assert (out.loc[maturity:].iloc[1:]["fut_pnl"] == 0).all()
        assert out.loc[maturity, "cost"] == pytest.approx(held * OLD.COST_PER_CONTRACT)
        assert out.loc[maturity, "fut_pnl"] == pytest.approx(
            -out.contracts_short.iloc[pos - 1] * (m.fut.iloc[pos] - m.fut.iloc[pos - 1]) * POINT_VALUE)

    def test_maturity_day_pnl_is_time_only(self):
        m = make_market(n=130, start="2024-01-02")
        maturity = m.index[100]
        bond = Bond("Short Corp", 0.05, maturity, face=100_000)
        out = run(m, single(bond))
        day = out.loc[maturity]
        prev_value = out.value.iloc[out.index.get_loc(maturity) - 1]
        assert day.rate_pnl == pytest.approx(0, abs=1e-9)  # the bond is worth 0 at both yields
        assert day.spread_pnl == pytest.approx(0, abs=1e-9)
        assert day.time_pnl == pytest.approx(-prev_value)  # the whole prior value leaves the book
        assert abs(day.time_pnl + day.carry) < 0.01 * bond.face  # about one day's pull to par

    def test_weekend_maturity_booked_next_trading_day(self):
        m = make_market(n=130, start="2024-01-02")
        maturity = pd.Timestamp("2024-06-15")  # a Saturday, inside the data
        assert maturity.dayofweek == 5 and maturity not in m.index
        out = run(m, single(Bond("Weekend Corp", 0.05, maturity, face=100_000)))
        friday, monday = pd.Timestamp("2024-06-14"), pd.Timestamp("2024-06-17")
        assert out.loc[friday, "carry"] == 0  # the final payment is not booked before the weekend
        assert out.loc[monday, "carry"] == pytest.approx(102_500)  # 2,500 coupon + 100,000 principal
        assert (out.loc[monday:, "value"] == 0).all()

    def test_maturity_on_rebalance_day_charges_once(self):
        m = make_market(n=130, start="2024-01-02")
        first = m.index.get_loc(futures_dv01(m).first_valid_index())
        pos = first + 2 * HedgeConfig().rebalance_every  # the close falls on a scheduled rebalance
        maturity = m.index[pos]
        out = run(m, single(Bond("Short Corp", 0.05, maturity, face=100_000_000)))
        held = out.contracts_short.iloc[pos - 1]
        assert held > 0  # a position is open the day before maturity
        assert out.loc[maturity, "cost"] == pytest.approx(held * OLD.COST_PER_CONTRACT)  # charged once
        assert (out.loc[maturity:, "contracts_short"] == 0).all()

    def test_unhedged_matches_total_return(self, market, out):
        start, end = market.index[0], market.index[-1]
        y0 = market.tsy.iloc[0] + market[SPREAD].iloc[0]
        y1 = market.tsy.iloc[-1] + market[SPREAD].iloc[-1]
        coupons = TEST_BOND.coupon * TEST_BOND.face / TEST_BOND.freq  # one payment, 2024-06-15
        expected = TEST_BOND.value(y1, end) - TEST_BOND.value(y0, start) + coupons
        assert out.unhedged.iloc[-1] == pytest.approx(expected)

    def test_flat_spread_has_no_spread_pnl(self, market):
        flat = market.assign(**{SPREAD: 0.01})
        assert run(flat).spread_pnl.abs().max() == pytest.approx(0, abs=1e-9)

    def test_flat_yields_raise_clear_error(self):
        with pytest.raises(ValueError, match="moving yields"):
            run(make_market(n=130, flat=True))

    def test_too_few_days_raise_clear_error(self):
        with pytest.raises(ValueError, match="30 days of data"):
            run(make_market(n=30))

    def test_flat_stretch_keeps_last_hedge_ratio(self, market):
        flat = market.copy()
        flat.iloc[70:, flat.columns.get_loc("tsy")] = flat.tsy.iloc[70]
        flat.iloc[70:, flat.columns.get_loc("fut")] = flat.fut.iloc[70]
        out = run(flat)  # the last 60 days have no yield moves
        assert out.contracts_short.iloc[-1] == round(out.bond_dv01.iloc[-1] / 80.0)

    def test_zn_contract_uses_its_roll_days(self, market):
        out = run(market, config=HedgeConfig(futures=ZN))
        assert out.index[out.roll].equals(ZN.roll_dates(market.index))
        assert len(out.index[out.roll]) > 0  # the synthetic data reaches a complete quarter-end month


@pytest.fixture(scope="module")
def pair():
    """The market and the two positions (test bond and other bond) for the multi-position tests."""
    m = make_market()
    return m, Position(TEST_BOND, SPREAD), Position(OTHER_BOND, SPREAD2)


class TestMultiPosition:
    def test_bond_columns_are_sums_of_single_bond_runs(self, pair):
        m, a, b = pair
        both = run(m, SimPortfolio([a, b]))
        only_a, only_b = run(m, SimPortfolio([a])), run(m, SimPortfolio([b]))
        for col in ["value", "bond_dv01", "bond_pnl", "time_pnl", "rate_pnl", "spread_pnl", "carry"]:
            assert both[col].to_numpy() == pytest.approx((only_a[col] + only_b[col]).to_numpy(), abs=1e-6)

    def test_per_position_columns_match_single_runs(self, pair):
        m, a, b = pair
        both = run(m, SimPortfolio([a, b]))
        only_a = run(m, SimPortfolio([a]))
        for col in ["value", "bond_dv01", "bond_pnl"]:
            assert both[f"{col}[{a.name}]"].to_numpy() == pytest.approx(only_a[col].to_numpy(), abs=1e-6)

    def test_per_position_columns_only_with_several_positions(self, pair):
        m, a, b = pair
        both = run(m, SimPortfolio([a, b]))
        assert {f"value[{a.name}]", f"bond_dv01[{a.name}]", f"bond_pnl[{a.name}]",
                f"value[{b.name}]", f"bond_dv01[{b.name}]", f"bond_pnl[{b.name}]"} <= set(both.columns)
        assert not any(c.startswith("value[") for c in run(m, SimPortfolio([a])).columns)

    def test_hedge_uses_summed_dv01(self, pair):
        m, a, b = pair
        both = run(m, SimPortfolio([a, b]))
        fut = futures_dv01(m)
        first = m.index.get_loc(fut.first_valid_index())
        total = both[f"bond_dv01[{a.name}]"].iloc[first] + both[f"bond_dv01[{b.name}]"].iloc[first]
        assert both.bond_dv01.iloc[first] == pytest.approx(total)
        assert both.contracts_short.iloc[first] == contracts_to_short(total, fut.iloc[first])

    def test_yield_is_value_weighted_average(self, pair):
        m, a, b = pair
        both = run(m, SimPortfolio([a, b]))
        i = 30
        ya, yb = m.tsy.iloc[i] + m[SPREAD].iloc[i], m.tsy.iloc[i] + m[SPREAD2].iloc[i]
        va = TEST_BOND.value(ya, m.index[i])
        vb = OTHER_BOND.value(yb, m.index[i])
        assert both.yield_.iloc[i] == pytest.approx((va * ya + vb * yb) / (va + vb))

    def test_close_out_only_after_last_maturity(self, pair):
        m, _, _ = pair
        early, late = m.index[60], m.index[100]
        # Face is large so the hedge is at least one contract while the later bond is still held.
        a = Position(Bond("Early Corp", 0.05, early, face=100_000_000), SPREAD)
        b = Position(Bond("Late Corp", 0.05, late, face=100_000_000), SPREAD2)
        out = run(m, SimPortfolio([a, b]))
        assert (out.loc[early:late].iloc[:-1]["contracts_short"] > 0).all()  # still hedged while one bond is held
        assert out.loc[late, "contracts_short"] == 0 and out.loc[late, "cost"] > 0
        assert (out.loc[late:, "contracts_short"] == 0).all()

    def test_close_out_on_last_maturity_when_both_mature_together(self):
        m = make_market(n=130, start="2024-01-02")
        day = m.index[100]
        a = Position(Bond("Same Corp", 0.05, day, face=1_000_000), SPREAD)
        b = Position(Bond("Twin Corp", 0.06, day, face=1_000_000), SPREAD2)
        out = run(m, SimPortfolio([a, b]))
        assert (out.loc[day:, "contracts_short"] == 0).all()
        assert (out.loc[day:, "value"] == 0).all()

    def test_yield_is_plain_mean_once_all_matured(self):
        m = make_market(n=130, start="2024-01-02")
        day = m.index[100]
        a = Position(Bond("Same Corp", 0.05, day, face=1_000_000), SPREAD)
        b = Position(Bond("Twin Corp", 0.06, day, face=1_000_000), SPREAD2)
        out = run(m, SimPortfolio([a, b]))
        expected = ((m.tsy + m[SPREAD]) + (m.tsy + m[SPREAD2])) / 2
        assert out.yield_.loc[day:].to_numpy() == pytest.approx(expected.loc[day:].to_numpy())

    def test_hedged_equals_sum_of_sources_with_two_bonds(self, pair):
        m, a, b = pair
        both = run(m, SimPortfolio([a, b]))
        parts = both.hedged_carry + both.hedged_rate + both.hedged_spread + both.hedged_cost
        assert parts.to_numpy() == pytest.approx(both.hedged.to_numpy(), abs=1e-6)


class TestRealData:
    """Checks the engine against the frozen copy tests/legacy_sim_v1.py on the cached market file, if it is on disk."""

    CACHE = ROOT / "data" / "raw" / "sim_market_data_DGS5_BAA10Y_ZFF_2020-01-02_2025-01-02.csv"

    @pytest.mark.skipif(not CACHE.exists(), reason="cached market file is not on disk")
    def test_matches_old_script_on_cached_data(self):
        new_market = load_market_data(OLD.START, OLD.END, "BAA10Y", cache_dir=self.CACHE.parent)
        old_market = OLD.load_market_data(OLD.START, OLD.END)
        old = OLD.run_sim(old_market)  # the script's own bond
        new = HedgeSimulation(SimPortfolio([Position(OLD.BOND, "BAA10Y")]), new_market,
                              HedgeConfig(ZF, OLD.REBALANCE_EVERY, OLD.COST_PER_CONTRACT, charge_rolls=False)).run()
        new = drop_new_columns(new)  # the old script has no treasury or hedge_dv01 column
        assert list(new.columns) == list(old.columns)
        pd.testing.assert_frame_equal(new, old, check_exact=False, rtol=0, atol=1e-9)


class TestSameAsOldScript:
    """The engine must reproduce the frozen tests/legacy_sim_v1.py for one bond, column for column.

    The old script charged no roll cost, so these comparisons use charge_rolls=False.
    """

    OLD_CONFIG = HedgeConfig(charge_rolls=False)

    def test_single_bond_matches_old_run_sim(self, market, monkeypatch):
        monkeypatch.setattr(OLD, "BOND", TEST_BOND)
        old_market = market[["tsy", SPREAD, "rf", "fut"]].rename(columns={SPREAD: "oas"})  # the old column name
        old = OLD.run_sim(old_market)
        new = drop_new_columns(HedgeSimulation(single(), market, self.OLD_CONFIG).run())
        assert list(new.columns) == list(old.columns)
        pd.testing.assert_frame_equal(new, old, check_exact=False, rtol=0, atol=1e-9)

    def test_single_bond_matches_old_run_sim_with_large_face(self, market, monkeypatch):
        big = Bond("Test Corp", 0.045, "2032-06-15", face=50_000_000)
        monkeypatch.setattr(OLD, "BOND", big)
        old_market = market[["tsy", SPREAD, "rf", "fut"]].rename(columns={SPREAD: "oas"})
        old = OLD.run_sim(old_market)
        new = drop_new_columns(run(market, single(big), self.OLD_CONFIG))
        pd.testing.assert_frame_equal(new, old, check_exact=False, rtol=0, atol=1e-9)


class TestMarketContract:
    """The engine must refuse market data loaded for another futures contract."""

    @pytest.mark.parametrize(
        ("key", "value"),
        [("treasury_series", "DGS10"), ("futures_ticker", "ZN=F")],
    )
    def test_mismatched_attr_raises_for_zf_config(self, key, value):
        m = make_market(n=30)
        m.attrs = {"treasury_series": "DGS5", "futures_ticker": "ZF=F", key: value}  # one key wrong
        with pytest.raises(ValueError, match=key):
            HedgeSimulation(single(), m, HedgeConfig(futures=ZF))

    @pytest.mark.parametrize(
        ("key", "value"),
        [("treasury_series", "DGS5"), ("futures_ticker", "ZF=F")],
    )
    def test_mismatched_attr_raises_for_zn_config(self, key, value):
        m = make_market(n=30)
        m.attrs = {"treasury_series": "DGS10", "futures_ticker": "ZN=F", key: value}  # one key wrong
        with pytest.raises(ValueError, match=key):
            HedgeSimulation(single(), m, HedgeConfig(futures=ZN))

    def test_matching_attrs_pass(self):
        m = make_market(n=30)
        m.attrs = {"treasury_series": ZF.treasury_series, "futures_ticker": ZF.ticker}
        sim = HedgeSimulation(single(), m, HedgeConfig(futures=ZF))
        assert sim.config.futures == ZF

    def test_no_attrs_pass(self):
        m = make_market(n=30)
        assert m.attrs == {}
        HedgeSimulation(single(), m, HedgeConfig(futures=ZN))  # synthetic data: no check


CURVE = ("DGS2", "DGS5", "DGS10")  # a short test curve; tenors 2, 5 and 10 years


def with_curve(m, curve=CURVE, offset=lambda tenor: 0.0):
    """Copy of `m` with one curve column per id, each the futures' Treasury yield plus offset(tenor)."""
    m = m.copy()
    for sid in curve:
        m[f"curve_{sid}"] = m.tsy + offset(CURVE_TENORS[sid])
    return m


def upward(tenor):
    """A time-invariant upward-sloping offset: 0.1% per year of tenor."""
    return 0.001 * tenor


class TestCurveConfig:
    def test_curve_is_sorted_and_deduplicated(self):
        cfg = HedgeConfig(curve_series=("DGS10", "DGS2", "DGS5", "DGS2"))
        assert cfg.curve_series == ("DGS2", "DGS5", "DGS10")

    def test_default_curve_is_none(self):
        assert HedgeConfig().curve_series is None

    def test_unknown_curve_id_raises(self):
        with pytest.raises(ValueError, match="unknown curve"):
            HedgeConfig(curve_series=("DGS2", "DGS99"))


class TestCurvePricing:
    def test_flat_curve_at_tsy_matches_curve_off(self, market):
        on = run(with_curve(market), config=HedgeConfig(curve_series=CURVE))
        off = run(market)
        for col in ["value", "bond_pnl", "hedged", "unhedged", "contracts_short"]:
            assert on[col].to_numpy() == pytest.approx(off[col].to_numpy(), abs=1e-9)

    def test_curve_off_treasury_is_tsy(self, market):
        out = run(market)
        assert out.treasury.to_numpy() == pytest.approx(market.tsy.to_numpy())

    def test_roll_down_lowers_treasury_as_bond_ages(self, market):
        m = with_curve(market, offset=upward)
        out = run(m, config=HedgeConfig(curve_series=CURVE))
        add_on = out.treasury - m.tsy  # the curve's offset at the remaining maturity, free of tsy moves
        assert (add_on.diff().dropna() < 0).all()  # shorter remaining life, lower offset every day

    def test_treasury_is_curve_at_remaining_maturity(self, market):
        m = with_curve(market, offset=upward)
        out = run(m, config=HedgeConfig(curve_series=CURVE))
        i = 30
        years = years_between(m.index[i], TEST_BOND.maturity)
        assert out.treasury.iloc[i] == pytest.approx(m.tsy.iloc[i] + np.interp(years, [2, 5, 10], [0.002, 0.005, 0.01]))
        assert out.yield_.iloc[i] == pytest.approx(out.treasury.iloc[i] + m[SPREAD].iloc[i])

    def test_missing_curve_column_raises(self, market):
        with pytest.raises(ValueError, match="curve column"):
            HedgeSimulation(single(), market, HedgeConfig(curve_series=CURVE))

    def test_attrs_curve_mismatch_raises(self, market):
        m = with_curve(market)
        m.attrs = {"curve_series": ["DGS2", "DGS5"]}
        with pytest.raises(ValueError, match="curve_series"):
            HedgeSimulation(single(), m, HedgeConfig(curve_series=CURVE))

    def test_attrs_curve_match_passes(self, market):
        m = with_curve(market)
        m.attrs = {"curve_series": list(CURVE)}
        HedgeSimulation(single(), m, HedgeConfig(curve_series=CURVE))

    def test_two_maturities_get_different_treasury(self, market):
        m = with_curve(market, offset=upward)
        a = Position(TEST_BOND, SPREAD)  # matures 2032
        b = Position(OTHER_BOND, SPREAD2)  # matures 2029, shorter so a lower offset
        out = run(m, SimPortfolio([a, b]), HedgeConfig(curve_series=CURVE))
        i = 30
        ta, tb = out[f"treasury[{a.name}]"].iloc[i], out[f"treasury[{b.name}]"].iloc[i]
        assert ta != pytest.approx(tb)
        assert ta > tb  # the longer bond is priced further out the upward curve


def half_beta_curve(m, slope=0.5, level=0.01):
    """Copy of `m` with every curve point equal to slope * tsy + level, so a bond's yield moves `slope` per tsy move."""
    m = m.copy()
    for sid in CURVE:
        m[f"curve_{sid}"] = slope * m.tsy + level
    return m


class TestYieldBeta:
    """With yield_beta on, the hedge is sized on each bond's DV01 times the regression beta on the Treasury yield."""

    CFG = HedgeConfig(curve_series=CURVE, yield_beta=True)

    def test_default_is_off_and_hedge_dv01_is_bond_dv01(self, market):
        out = run(with_curve(market), config=HedgeConfig(curve_series=CURVE))
        assert HedgeConfig().yield_beta is False
        np.testing.assert_array_equal(out.hedge_dv01.to_numpy(), out.bond_dv01.to_numpy())

    def test_no_curve_beta_is_one(self, market):
        on = run(market, config=HedgeConfig(yield_beta=True))  # no curve, so the beta is 1
        off = run(market)
        pd.testing.assert_frame_equal(on, off)

    def test_beta_is_slope_after_first_window_and_one_before(self):
        m = half_beta_curve(make_market())
        out = run(m, config=self.CFG)
        window = HedgeConfig().dv01_window
        np.testing.assert_array_equal(out.hedge_dv01.iloc[:window].to_numpy(), out.bond_dv01.iloc[:window].to_numpy())
        assert out.hedge_dv01.iloc[window:].to_numpy() == pytest.approx(0.5 * out.bond_dv01.iloc[window:].to_numpy(), rel=1e-6)

    def test_contracts_sized_on_hedge_dv01(self):
        m = half_beta_curve(make_market())
        out = run(m, config=self.CFG)
        first = m.index.get_loc(futures_dv01(m).first_valid_index())
        assert out.hedge_dv01.iloc[first] < out.bond_dv01.iloc[first]  # the beta has taken effect by the first rebalance
        assert out.contracts_short.iloc[first] == contracts_to_short(out.hedge_dv01.iloc[first], futures_dv01(m).iloc[first])

    def test_beta_leaves_pricing_unchanged(self):
        m = half_beta_curve(make_market())
        on = run(m, config=self.CFG)
        off = run(m, config=HedgeConfig(curve_series=CURVE))
        for col in ["value", "bond_dv01", "treasury", "yield_", "bond_pnl", "time_pnl", "rate_pnl", "spread_pnl"]:
            pd.testing.assert_series_equal(on[col], off[col])

    def test_beta_uses_days_before_start(self):
        m = half_beta_curve(make_market())
        start = m.index[80]
        warm = HedgeSimulation(single(), m, self.CFG).run(start=start)
        full = run(m, config=self.CFG)
        pd.testing.assert_series_equal(warm.hedge_dv01, full.hedge_dv01.loc[start:], check_names=False)
        assert warm.hedge_dv01.iloc[0] == pytest.approx(0.5 * warm.bond_dv01.iloc[0], rel=1e-6)  # estimated, not 1.0

    def test_beta_uses_no_later_day(self):
        m = half_beta_curve(make_market())
        later = m.copy()  # the curve moves twice as fast from row 100 on; earlier betas must not change
        for sid in CURVE:
            later.iloc[100:, later.columns.get_loc(f"curve_{sid}")] = (2 * m.tsy + 0.01).iloc[100:].to_numpy()
        a, b = run(m, config=self.CFG), run(later, config=self.CFG)
        np.testing.assert_array_equal(a.hedge_dv01.iloc[:100].to_numpy(), b.hedge_dv01.iloc[:100].to_numpy())
        assert (a.hedge_dv01.iloc[100:].to_numpy() != b.hedge_dv01.iloc[100:].to_numpy()).any()

    def test_flat_treasury_keeps_beta_one(self):
        m = make_market()
        m.iloc[:90, m.columns.get_loc("tsy")] = 0.04  # no Treasury moves on rows 1-89: no slope in those windows
        m = half_beta_curve(m)
        out = run(m, config=self.CFG)
        np.testing.assert_array_equal(out.hedge_dv01.iloc[60:90].to_numpy(), out.bond_dv01.iloc[60:90].to_numpy())

    def test_nan_curve_before_start_raises_with_beta(self):
        m = half_beta_curve(make_market())
        m.iloc[10, m.columns.get_loc("curve_DGS5")] = np.nan  # the beta regression reads every row
        with pytest.raises(ValueError, match="'curve_DGS5' is NaN"):
            HedgeSimulation(single(), m, self.CFG).run(start=m.index[80])
        HedgeSimulation(single(), m, HedgeConfig(curve_series=CURVE)).run(start=m.index[80])  # no beta: fine

    def test_yield_beta_must_be_bool(self):
        with pytest.raises(ValueError, match="yield_beta"):
            HedgeConfig(yield_beta="yes")


class TestLeverage:
    """With leverage, NAV is the first-day value over the leverage and the rest is a fixed loan that costs the financing rate."""

    @staticmethod
    def levered(market, leverage=2.0, spread=0.0, start=None):
        """The test bond at `leverage`, financed at the market's rf column plus `spread`."""
        cfg = HedgeConfig(leverage=leverage, financing_spread=spread)
        return HedgeSimulation(single(), market, cfg).run(start=start)

    def test_unlevered_has_no_financing_columns(self, out):
        assert "financing" not in out.columns and "hedged_financing" not in out.columns
        assert "leverage" not in out.attrs

    def test_leverage_one_costs_nothing(self, market, out):
        lev = self.levered(market, leverage=1.0)
        assert (lev.financing == 0).all()
        pd.testing.assert_series_equal(lev.unhedged, out.unhedged)
        pd.testing.assert_series_equal(lev.hedged, out.hedged)

    def test_nav_and_loan_from_first_day(self, market):
        lev = self.levered(market, leverage=2.0)
        first_value = lev.value.iloc[0]
        assert lev.attrs["leverage"] == 2.0
        assert lev.attrs["nav"] == pytest.approx(first_value / 2)
        assert lev.attrs["loan"] == pytest.approx(first_value - first_value / 2)

    def test_nav_is_set_on_the_first_reported_day(self, market):
        start = market.index[80]
        lev = self.levered(market, leverage=2.0, start=start)
        assert lev.attrs["nav"] == pytest.approx(lev.value.iloc[0] / 2)  # the value on `start`, not on day 0

    def test_first_day_has_no_financing(self, rf_market):
        assert self.levered(rf_market).financing.iloc[0] == 0

    def test_financing_uses_previous_day_rate(self, rf_market):
        lev = self.levered(rf_market, leverage=2.0)
        loan = lev.attrs["loan"]
        dates, rates = rf_market.index, rf_market.rf
        i = 40
        expected = loan * rates.iloc[i - 1] * years_between(dates[i - 1], dates[i])  # yesterday's rate, no look-ahead
        assert lev.financing.iloc[i] == pytest.approx(expected)
        assert lev.financing.iloc[i] != pytest.approx(loan * rates.iloc[i] * years_between(dates[i - 1], dates[i]))

    def test_financing_spread_adds_to_rate(self, rf_market):
        base = self.levered(rf_market, leverage=2.0)
        wider = self.levered(rf_market, leverage=2.0, spread=0.005)  # 50 bp
        loan = base.attrs["loan"]
        extra = (wider.financing - base.financing).iloc[1:]
        expected = loan * 0.005 * np.array([years_between(a, b) for a, b in zip(rf_market.index[:-1], rf_market.index[1:])])
        assert extra.to_numpy() == pytest.approx(expected)

    def test_loan_is_fixed(self, rf_market):
        lev = self.levered(rf_market, leverage=2.0)
        loan = lev.attrs["loan"]
        i = 60
        years = years_between(rf_market.index[i - 1], rf_market.index[i])
        assert lev.financing.iloc[i] == pytest.approx(loan * rf_market.rf.iloc[i - 1] * years)

    def test_hedged_equals_sources_with_financing(self, rf_market):
        lev = self.levered(rf_market, leverage=2.0)
        parts = lev.hedged_carry + lev.hedged_rate + lev.hedged_spread + lev.hedged_cost + lev.hedged_financing
        assert parts.to_numpy() == pytest.approx(lev.hedged.to_numpy(), abs=1e-6)

    def test_financing_comes_off_both_pnls(self, market):
        lev = self.levered(market, leverage=2.0)
        assert lev.unhedged.to_numpy() == pytest.approx((lev.bond_pnl + lev.carry - lev.financing).cumsum().to_numpy())
        assert lev.hedged_financing.to_numpy() == pytest.approx((-lev.financing).cumsum().to_numpy())
        assert lev.financing.sum() > 0

    def test_loan_repaid_on_close_out_day(self, rf_market):
        # The only bond matures on row 60, so that is the close-out day. Its period accrues up to it
        # (years_between of the two days, at the previous day's rate), and nothing accrues after it.
        m = rf_market
        maturity = m.index[60]
        lev = HedgeSimulation(single(Bond("Short Corp", 0.05, maturity, face=100_000)), m,
                              HedgeConfig(leverage=2.0)).run()
        i = 60
        expected = lev.attrs["loan"] * m.rf.iloc[i - 1] * years_between(m.index[i - 1], maturity)
        assert lev.financing.iloc[i] == pytest.approx(expected)  # the close-out day itself accrues
        assert expected > 0
        assert (lev.loc[maturity:].iloc[1:].financing == 0).all()  # the loan is repaid: no financing after it
        assert lev.hedged_financing.iloc[-1] == pytest.approx(lev.hedged_financing.loc[maturity])

    @pytest.mark.parametrize("kwargs, match", [
        ({"leverage": 0.5}, "leverage"),
        ({"leverage": float("nan")}, "leverage"),
        ({"leverage": float("inf")}, "leverage"),
        ({"leverage": 2.0, "financing_spread": float("nan")}, "financing_spread"),
        ({"leverage": 2.0, "financing_series": ""}, "financing_series"),
    ])
    def test_bad_leverage_settings_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            HedgeConfig(**kwargs)

    def test_missing_financing_column_raises(self, market):
        with pytest.raises(ValueError, match="financing column"):
            HedgeSimulation(single(), market, HedgeConfig(leverage=2.0, financing_series="MISSING"))

    def test_nan_financing_rate_from_start_raises(self, rf_market):
        m = rf_market.copy()
        m.iloc[90, m.columns.get_loc("rf")] = np.nan
        with pytest.raises(ValueError, match="'rf' is NaN"):
            HedgeSimulation(single(), m, HedgeConfig(leverage=2.0)).run(start=m.index[80])


class TestWarmStart:
    def test_output_starts_at_start(self, market):
        start = market.index[80]
        out = HedgeSimulation(single(), market).run(start=start)
        assert out.index.equals(market.index[market.index >= start])

    def test_hedge_on_first_row_when_history_exists(self, market):
        first = market.index.get_loc(futures_dv01(market).first_valid_index())
        start = market.index[first + 5]  # the DV01 estimate is already there, from rows before start
        out = HedgeSimulation(single(), market).run(start=start)
        assert out.contracts_short.iloc[0] != 0
        dv01 = futures_dv01(market).loc[start]  # the estimate comes from the full market, not from the window
        assert out.contracts_short.iloc[0] == contracts_to_short(out.bond_dv01.iloc[0], dv01)

    def test_first_row_has_no_pnl(self, market):
        first = market.index.get_loc(futures_dv01(market).first_valid_index())
        out = HedgeSimulation(single(), market).run(start=market.index[first + 5])
        for col in ["bond_pnl", "time_pnl", "rate_pnl", "spread_pnl", "carry", "fut_pnl"]:
            assert out[col].iloc[0] == 0

    def test_start_none_is_unchanged(self, market):
        pd.testing.assert_frame_equal(HedgeSimulation(single(), market).run(start=None), run(market))

    def test_start_past_data_raises(self, market):
        with pytest.raises(ValueError, match="on or after start"):
            HedgeSimulation(single(), market).run(start="2030-01-01")
