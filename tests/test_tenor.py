"""Tests for bonds.tenor: date parsing, year shifts and exact years to maturity."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from bonds import tenor


class TestToDate:
    @pytest.mark.parametrize("v", ["2031-11-10", date(2031, 11, 10), datetime(2031, 11, 10, 15, 30),
                                   pd.Timestamp("2031-11-10"), np.datetime64("2031-11-10")])
    def test_types(self, v):
        assert tenor._to_date(v) == date(2031, 11, 10)

    def test_bad_string(self):
        with pytest.raises(ValueError):
            tenor._to_date("11/10/2031")


class TestShiftYears:
    def test_basic(self):
        assert tenor._shift_years(date(2026, 11, 10), 5) == date(2031, 11, 10)
        assert tenor._shift_years(date(2028, 2, 29), 1) == date(2029, 2, 28)
        assert tenor._shift_years(date(2028, 2, 29), 4) == date(2032, 2, 29)
        assert tenor._shift_years(date(2028, 2, 29), -1) == date(2027, 2, 28)


class TestYearsToMaturity:
    def test_module_asserts(self):
        assert tenor.years_to_maturity("2031-11-10", "2026-11-10") == 5.0
        assert tenor.years_to_maturity("2027-05-10", "2026-11-10") == 181 / 365
        assert tenor.years_to_maturity("2028-11-10", "2028-05-10") == 184 / 366
        assert tenor.years_to_maturity("2032-02-29", "2027-02-28") == 5.0
        assert tenor.years_to_maturity(date(2026, 11, 10), "2026-11-10") == 0

    def test_matured_raises(self):
        with pytest.raises(ValueError):
            tenor.years_to_maturity("2020-01-01", "2026-01-01")

    def test_monotonic_and_daily_step(self):
        """Over 12 years of daily 'today's, value must fall every day by ~1/365 or 1/366."""
        mat = date(2036, 2, 29)
        prev = None
        worst = 0
        for k in range(0, 365 * 12):
            t = date(2024, 1, 1) + timedelta(days=k)
            if t > mat:
                break
            v = tenor.years_to_maturity(mat, t)
            if prev is not None:
                step = prev - v
                assert step > 0, (t, prev, v)
                worst = max(worst, abs(step - 1 / 365.25))
            prev = v
        assert worst < 1 / 365 - 1 / 366 + 1e-6, worst

    def test_vs_act_365_25(self):
        """Should stay within ~1 day of ACT/365.25 for long tenors."""
        for mat in ["2031-11-10", "2036-02-29", "2035-07-15"]:
            m = date.fromisoformat(mat)
            t = date(2026, 11, 11)
            approx = (m - t).days / 365.25
            assert abs(tenor.years_to_maturity(m, t) - approx) < 2 / 365, mat

    def test_today_is_leap_day(self):
        v = tenor.years_to_maturity("2031-02-28", "2028-02-29")
        assert 2.99 < v < 3.0


class TestYearsBetween:
    @pytest.mark.parametrize("start,end,expected", [
        ("2026-11-10", "2031-11-10", 5.0),
        ("2026-11-10", "2027-05-10", 181 / 365),
        ("2028-05-10", "2028-11-10", 184 / 366),
        ("2026-11-10", "2026-11-10", 0.0),
        (date(2024, 2, 29), "2028-02-29", 4.0),
    ])
    def test_positive_when_end_is_later(self, start, end, expected):
        assert tenor.years_between(start, end) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize("start,end", [
        ("2026-11-10", "2031-11-10"),
        ("2026-11-10", "2027-05-10"),
        ("2028-05-10", "2028-11-10"),
        ("2028-02-29", "2031-02-28"),
    ])
    def test_negative_when_end_has_passed(self, start, end):
        assert tenor.years_between(end, start) == pytest.approx(-tenor.years_between(start, end), abs=1e-12)
        assert tenor.years_between(end, start) < 0

    @pytest.mark.parametrize("start,end", [
        (pd.Timestamp("2026-01-01"), np.datetime64("2026-07-01")),
        (datetime(2026, 1, 1, 15, 30), date(2026, 7, 1)),
        ("2026-01-01", pd.Timestamp("2026-07-01")),
    ])
    def test_accepts_every_date_type(self, start, end):
        assert tenor.years_between(start, end) == pytest.approx(181 / 365, abs=1e-12)

    def test_years_to_maturity_uses_it(self):
        assert tenor.years_to_maturity("2031-11-10", "2026-11-10") == tenor.years_between("2026-11-10", "2031-11-10")

    def test_bad_string(self):
        with pytest.raises(ValueError):
            tenor.years_between("11/10/2026", "2031-11-10")


class TestBoolRejected:
    @pytest.mark.parametrize("v", [True, False])
    def test_years_between_rejects_bool(self, v):
        with pytest.raises(ValueError, match="bool"):
            tenor.years_between(v, "2031-11-10")
        with pytest.raises(ValueError, match="bool"):
            tenor.years_between("2026-11-10", v)

    @pytest.mark.parametrize("v", [True, False])
    def test_years_to_maturity_rejects_bool(self, v):
        with pytest.raises(ValueError, match="bool"):
            tenor.years_to_maturity(v, "2026-11-10")
        with pytest.raises(ValueError, match="bool"):
            tenor.years_to_maturity("2031-11-10", v)

    def test_to_date_rejects_bool(self):
        with pytest.raises(ValueError, match="bool"):
            tenor._to_date(True)
