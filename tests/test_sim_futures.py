"""Tests for sim.futures: contract rules, roll dates, the futures DV01 and the contract count.

All data is synthetic: no FRED or Yahoo calls are made.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from sim.futures import (
    ZF,
    ZN,
    ZN_CALENDAR,
    CMEHolidayCalendar,
    FuturesContract,
    contracts_to_short,
    find_roll_dates,
    futures_dv01,
)

POINT_VALUE = 1_000  # $ per point for ZF and ZN


def make_market(n=130, start="2024-01-02", seed=0, flat=False):
    """Synthetic market data on business days with the futures price moving -dv01 per bp of tsy."""
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    d_y = np.zeros(n) if flat else rng.normal(0, 0.0005, n)  # ~5bp a day
    d_y[0] = 0
    tsy = 0.04 + np.cumsum(d_y)
    oas = np.full(n, 0.01) if flat else 0.01 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    fut = 110 - np.cumsum(d_y) * 10_000 * 80 / POINT_VALUE  # DV01 of $80 per contract
    return pd.DataFrame({"tsy": tsy, "oas": oas, "rf": 0.05, "fut": fut}, index=idx)


@pytest.fixture(scope="module")
def market():
    return make_market()


class TestFindRollDates:
    def test_one_roll_per_quarter_start_month(self):
        idx = pd.bdate_range("2024-01-02", "2024-12-31")
        rolls = find_roll_dates(idx)
        assert list(rolls.month) == [4, 7, 10]  # Jan 2 is the first day of the data, so it is skipped

    def test_roll_is_first_trading_day_of_month(self):
        idx = pd.bdate_range("2023-12-01", "2024-12-31")
        rolls = find_roll_dates(idx)
        assert list(rolls) == [pd.Timestamp(d) for d in ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]]
        for roll in rolls:
            month_days = idx[(idx.year == roll.year) & (idx.month == roll.month)]
            assert roll == month_days[0]

    def test_holiday_pushes_roll_to_next_trading_day(self):
        idx = pd.bdate_range("2023-12-01", "2024-02-29").difference(pd.DatetimeIndex(["2024-01-01"]))
        assert list(find_roll_dates(idx)) == [pd.Timestamp("2024-01-02")]

    def test_first_day_of_data_is_not_a_roll(self):
        idx = pd.bdate_range("2024-04-01", "2024-04-30")
        assert len(find_roll_dates(idx)) == 0

    def test_non_quarter_months_ignored(self):
        idx = pd.bdate_range("2024-01-02", "2024-03-29")
        assert list(find_roll_dates(idx)) == []

    def test_quarter_end_month_has_no_roll(self):
        idx = pd.bdate_range("2024-03-01", "2024-03-29")
        assert len(find_roll_dates(idx)) == 0

    def test_empty_index(self):
        assert len(find_roll_dates(pd.DatetimeIndex([]))) == 0

    def test_default_rule_is_quarter_start(self):
        idx = pd.bdate_range("2023-12-01", "2024-12-31")
        assert list(find_roll_dates(idx)) == list(find_roll_dates(idx, "quarter_start"))

    def test_unknown_rule_raises(self):
        with pytest.raises(ValueError, match="roll rule"):
            find_roll_dates(pd.bdate_range("2024-01-02", periods=5), "monthly")


class TestZnRollRule:
    def test_rolls_six_trading_days_before_last_day_of_quarter_month(self):
        idx = pd.bdate_range("2024-01-02", "2024-06-28")
        # Good Friday 3/29/2024 is a holiday, so March's last business day is Thu 3/28. Six business
        # days back: 3/27, 3/26, 3/25, 3/22, 3/21, 3/20 -> roll 3/20. June ends Fri 6/28 -> roll 6/20.
        assert list(find_roll_dates(idx, "zn")) == [pd.Timestamp("2024-03-20"), pd.Timestamp("2024-06-20")]

    def test_good_friday_is_not_a_business_day(self):
        assert ZN_CALENDAR.rollback(pd.Timestamp("2024-03-29")) == pd.Timestamp("2024-03-28")

    def test_columbus_day_is_a_business_day(self):
        # Mon 10/14/2024 is Columbus Day. Treasury futures trade that day, so it counts.
        assert ZN_CALENDAR.rollback(pd.Timestamp("2024-10-14")) == pd.Timestamp("2024-10-14")

    def test_veterans_day_is_a_business_day(self):
        # Mon 11/11/2024 is Veterans Day, a business day for Treasury futures
        assert ZN_CALENDAR.rollback(pd.Timestamp("2024-11-11")) == pd.Timestamp("2024-11-11")

    def test_juneteenth_is_a_holiday_from_2022(self):
        assert ZN_CALENDAR.rollback(pd.Timestamp("2024-06-19")) == pd.Timestamp("2024-06-18")
        assert ZN_CALENDAR.rollback(pd.Timestamp("2021-06-18")) == pd.Timestamp("2021-06-18")  # before 2022: not a holiday

    def test_calendar_holidays_for_2024(self):
        holidays = CMEHolidayCalendar().holidays("2024-01-01", "2024-12-31")
        assert list(holidays.strftime("%m-%d")) == ["01-01", "01-15", "02-19", "03-29", "05-27", "06-19",
                                                    "07-04", "09-02", "11-28", "12-25"]

    def test_new_years_eve_is_a_business_day_when_jan_1_is_a_saturday(self):
        # Sat 1 Jan 2022 is the federal observed holiday, but CME trades Fri 31 Dec 2021, so it is not a holiday
        assert ZN_CALENDAR.rollback(pd.Timestamp("2021-12-31")) == pd.Timestamp("2021-12-31")
        assert pd.Timestamp("2021-12-31") not in CMEHolidayCalendar().holidays("2021-12-01", "2021-12-31")

    def test_new_years_day_on_sunday_is_observed_monday(self):
        # Sun 1 Jan 2023 moves to Mon 2 Jan, as for the other holidays
        holidays = CMEHolidayCalendar().holidays("2023-01-01", "2023-01-31")
        assert pd.Timestamp("2023-01-02") in holidays and pd.Timestamp("2023-01-01") not in holidays

    def test_zn_dec_2021_roll_is_2021_12_22(self):
        # Last business day is Fri 31 Dec (not a holiday). Sat 25 Dec is observed Fri 24 Dec, so it is closed.
        # Six business days back from 12/31: 12/30, 12/29, 12/28, 12/27, 12/23, 12/22 -> roll 12/22.
        idx = pd.bdate_range("2021-12-01", "2021-12-31")
        assert list(find_roll_dates(idx, "zn")) == [pd.Timestamp("2021-12-22")]

    def test_only_mar_jun_sep_dec(self):
        idx = pd.bdate_range("2024-01-02", "2024-12-31")
        assert list(find_roll_dates(idx, "zn").month) == [3, 6, 9, 12]

    def test_cut_off_quarter_month_skipped(self):
        idx = pd.bdate_range("2024-01-02", "2024-03-19")  # the data ends the day before the March roll date (3/20)
        assert len(find_roll_dates(idx, "zn")) == 0

    def test_partial_month_after_roll_still_rolls(self):
        # Data ends 3/27, after the March roll date 3/20. The last days of March are not in the data,
        # but the roll is counted on the calendar, not the rows, so it is still 3/20.
        idx = pd.bdate_range("2024-01-02", "2024-03-27")
        assert list(find_roll_dates(idx, "zn")) == [pd.Timestamp("2024-03-20")]

    def test_missing_rows_near_month_end_do_not_shift_roll(self):
        full = pd.bdate_range("2024-01-02", "2024-06-28")
        gappy = full.difference(pd.DatetimeIndex(["2024-03-27", "2024-03-28", "2024-03-29"]))  # the last days of March
        assert list(find_roll_dates(full, "zn")) == list(find_roll_dates(gappy, "zn"))  # 3/20 both times

    def test_missing_roll_date_rolls_on_next_row(self):
        idx = pd.bdate_range("2024-01-02", "2024-06-28").difference(pd.DatetimeIndex(["2024-03-20"]))
        assert list(find_roll_dates(idx, "zn")) == [pd.Timestamp("2024-03-21"), pd.Timestamp("2024-06-20")]

    def test_no_row_in_month_on_or_after_roll_skips_month(self):
        # March rows stop at 3/19, the day before the roll date, and the data continues into April
        idx = pd.bdate_range("2024-01-02", "2024-06-28").difference(pd.bdate_range("2024-03-20", "2024-03-31"))
        assert list(find_roll_dates(idx, "zn")) == [pd.Timestamp("2024-06-20")]

    def test_holiday_is_not_counted_as_business_day(self):
        # Dec 2024: the last business day is 12/31. Six business days before it is 12/20, because Christmas
        # (12/25) is skipped; counting it as a business day would give 12/23
        idx = pd.bdate_range("2024-12-02", "2024-12-31")
        assert list(find_roll_dates(idx, "zn")) == [pd.Timestamp("2024-12-20")]

    def test_short_quarter_month_skipped(self):
        idx = pd.bdate_range("2024-03-25", "2024-03-31")  # starts after the March roll date (3/20), so 3/25 is index[0]
        assert len(find_roll_dates(idx, "zn")) == 0

    def test_empty_index(self):
        assert len(find_roll_dates(pd.DatetimeIndex([]), "zn")) == 0


class TestFuturesContract:
    def test_constants(self):
        assert ZF == FuturesContract("ZF=F", "DGS5", 1_000, "quarter_start")
        assert ZN == FuturesContract("ZN=F", "DGS10", 1_000, "zn")

    def test_defaults(self):
        c = FuturesContract("TEST=F", "DGS5")
        assert c.point_value == 1_000 and c.roll_rule == "quarter_start"

    def test_roll_dates_uses_own_rule(self):
        idx = pd.bdate_range("2024-01-02", "2024-06-28")
        assert ZN.roll_dates(idx).equals(find_roll_dates(idx, "zn"))
        assert ZF.roll_dates(idx).equals(find_roll_dates(idx))

    def test_unknown_roll_rule_raises(self):
        with pytest.raises(ValueError, match="roll_rule"):
            FuturesContract("X=F", "DGS5", roll_rule="monthly")

    @pytest.mark.parametrize("bad", [0, -1_000, float("nan")])
    def test_non_positive_point_value_raises(self, bad):
        with pytest.raises(ValueError, match="point_value"):
            FuturesContract("X=F", "DGS5", point_value=bad)

    def test_is_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            ZF.point_value = 2_000


class TestFuturesDv01:
    def test_recovers_known_dv01(self, market):
        dv = futures_dv01(market).dropna()
        assert len(dv) > 0 and dv.to_numpy() == pytest.approx(80.0, rel=1e-6)

    def test_default_contract_is_zf(self, market):
        assert futures_dv01(market).equals(futures_dv01(market, ZF))

    def test_same_index_and_no_missing_after_first_estimate(self, market):
        dv = futures_dv01(market)
        assert dv.index.equals(market.index)
        assert not dv.loc[dv.first_valid_index():].isna().any()

    def test_window_start_not_backfilled(self, market):
        dv = futures_dv01(market, window=20)
        first = dv.index.get_loc(dv.first_valid_index())
        assert 0 < first <= 20 and dv.iloc[:first].isna().all()  # no look-ahead before a full window

    def test_roll_gap_left_out(self, market):
        jumped = market.copy()
        for roll in find_roll_dates(jumped.index):
            jumped.loc[roll:, "fut"] += 2.0  # contract gap at each roll
        assert futures_dv01(jumped).dropna().to_numpy() == pytest.approx(80.0, rel=1e-6)

    def test_zn_roll_gap_left_out(self, market):
        jumped = market.copy()
        for roll in ZN.roll_dates(jumped.index):
            jumped.loc[roll:, "fut"] += 2.0  # contract gap at each ZN roll
        assert futures_dv01(jumped, ZN).dropna().to_numpy() == pytest.approx(80.0, rel=1e-6)

    def test_point_value_scales_estimate(self, market):
        # a contract worth $2,000 a point moves twice as much $ per unit of price, so the DV01 doubles
        double = FuturesContract("TEST=F", "DGS5", point_value=2_000)
        assert futures_dv01(market, double).dropna().to_numpy() == pytest.approx(160.0, rel=1e-6)

    def test_window_with_a_roll_still_estimates(self, market):
        dv = futures_dv01(market)
        first_roll = market.index.get_loc(find_roll_dates(market.index)[0])
        assert first_roll < 60 + 63 and dv.iloc[first_roll:].notna().all()

    def test_first_estimate_on_row_window(self, market):
        dv = futures_dv01(market)
        assert market.index.get_loc(dv.first_valid_index()) == 60  # row 0 has no change, so 60 changes end on row 60

    def test_first_estimate_on_row_window_with_roll(self):
        m = make_market(n=130, start="2024-03-01")  # the Apr 1 roll is on row 21
        dv = futures_dv01(m)
        assert m.index.get_loc(find_roll_dates(m.index)[0]) == 21
        assert m.index.get_loc(dv.first_valid_index()) == 60  # the roll's change is left out, but the window still fills

    def test_wrong_sign_window_is_nan(self, market):
        noisy = market.copy()
        later = noisy.index[40:]
        noisy.loc[later, "fut"] = noisy.fut.iloc[39] + (noisy.tsy.loc[later] - noisy.tsy.iloc[39]) * 10_000 * 0.08
        dv = futures_dv01(noisy)
        assert (dv.dropna() > 0).all()
        assert dv.iloc[99:].isna().all()  # windows of rows 40 onward are all the wrong sign: no estimate, no fill

    def test_positive_when_price_falls_as_yield_rises(self, market):
        assert (futures_dv01(market).dropna() > 0).all()

    def test_flat_yields_raise_clear_error(self):
        with pytest.raises(ValueError, match="moving yields"):
            futures_dv01(make_market(n=130, flat=True))

    def test_too_few_days_raise_clear_error(self):
        with pytest.raises(ValueError, match="30 days of data"):
            futures_dv01(make_market(n=30))


class TestContractsToShort:
    @pytest.mark.parametrize("bond_dv01, fut_dv01, expected", [
        (800, 80, 10), (839, 80, 10), (841, 80, 11), (0, 80, 0), (30, 80, 0),
    ])
    def test_rounds_to_whole_contracts(self, bond_dv01, fut_dv01, expected):
        assert contracts_to_short(bond_dv01, fut_dv01) == expected

    def test_returns_int(self):
        assert isinstance(contracts_to_short(800.0, 80.0), int)

    @pytest.mark.parametrize("bad", [0.0, -80.0, float("nan"), float("inf")])
    def test_bad_futures_dv01_raises(self, bad):
        with pytest.raises(ValueError, match="futures DV01"):
            contracts_to_short(800.0, bad)
