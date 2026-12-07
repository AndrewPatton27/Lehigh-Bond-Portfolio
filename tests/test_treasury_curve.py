"""Tests for rates.treasury_curve: curve, interpolation and spread. FRED is mocked."""
import os
from datetime import date
from unittest import mock

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("FRED_API_KEY", "x" * 32)
import importlib  # noqa: E402

# rates.treasury_curve is also the name of the function that rates re-exports, so get the module explicitly
treasury_curve = importlib.import_module("rates.treasury_curve")  # noqa: E402


class TestCurve:
    CURVE = pd.Series({5: 0.0482, 7: 0.0490, 10: 0.0499})

    def test_treasury_curve_common_date(self):
        idx = pd.to_datetime(["2026-11-05", "2026-11-06", "2026-11-09"])
        data = {
            "DGS5": pd.Series([4.80, 4.82, np.nan], index=idx),
            "DGS7": pd.Series([4.88, 4.90, 4.91], index=idx),
            "DGS10": pd.Series([4.97, 4.99, 5.00], index=idx),
        }
        with mock.patch.object(treasury_curve, "get_latest", side_effect=lambda sid, n: data[sid]):
            c = treasury_curve.treasury_curve()
        assert c.attrs["as_of"] == date(2026, 11, 6)
        assert c[5] == pytest.approx(0.0482, abs=1e-15)
        assert list(c.index) == [5, 7, 10]

    def test_treasury_curve_empty(self):
        s = pd.Series([np.nan], index=pd.to_datetime(["2026-11-05"]))
        with mock.patch.object(treasury_curve, "get_latest", return_value=s):
            with pytest.raises(RuntimeError):
                treasury_curve.treasury_curve()

    @pytest.mark.filterwarnings("ignore:.*flat extrapolation:UserWarning")  # the 3 and 20 year cases warn
    @pytest.mark.parametrize("yrs,exp", [(5, 0.0482), (7, 0.0490), (10, 0.0499),
                                         (6, 0.0486), (8.5, 0.04945), (3, 0.0482), (20, 0.0499)])
    def test_treasury_yield_interp(self, yrs, exp):
        with mock.patch.object(treasury_curve, "treasury_curve", return_value=self.CURVE):
            assert treasury_curve.treasury_yield(yrs) == pytest.approx(exp, abs=1e-15)

    def test_spread_bp_precision(self):
        with mock.patch.object(treasury_curve, "treasury_curve", return_value=self.CURVE):
            s = treasury_curve.spread(0.0612, 6)
        assert s * 1e4 == pytest.approx(126, abs=1e-9)  # 126 bp

    def test_curve_not_cached(self):
        """treasury_curve has no cache (removed 2026-11-17): each call fetches all 3 tenors again."""
        s = pd.Series([4.8], index=pd.to_datetime(["2026-11-05"]))
        with mock.patch.object(treasury_curve, "get_latest", return_value=s) as gl:
            treasury_curve.treasury_curve()
            treasury_curve.treasury_curve()
        assert gl.call_count == 6



class TestCurveReuse:
    CURVE = pd.Series({5: 0.0482, 7: 0.0490, 10: 0.0499})

    def test_yield_with_given_curve_makes_no_requests(self):
        with mock.patch.object(treasury_curve, "get_latest") as gl:
            assert treasury_curve.treasury_yield(6, self.CURVE) == pytest.approx(0.0486, abs=1e-15)
        gl.assert_not_called()

    def test_spread_with_given_curve_makes_no_requests(self):
        with mock.patch.object(treasury_curve, "get_latest") as gl:
            values = [treasury_curve.spread(0.0612, 6, self.CURVE) for _ in range(50)]
        gl.assert_not_called()
        assert values == [values[0]] * 50 and values[0] * 1e4 == pytest.approx(126, abs=1e-9)

    def test_many_bonds_fetch_the_curve_once(self):
        with mock.patch.object(treasury_curve, "treasury_curve", return_value=self.CURVE) as tc:
            curve = treasury_curve.treasury_curve()
            for years in (5, 6, 7, 8, 9, 10):
                treasury_curve.spread(0.06, years, curve)
        assert tc.call_count == 1


class TestExtrapolationWarning:
    CURVE = pd.Series({5: 0.0482, 7: 0.0490, 10: 0.0499})

    @pytest.mark.parametrize("years,edge", [(3, 0.0482), (20, 0.0499)])
    def test_outside_the_curve_warns_and_holds_the_end_value(self, years, edge):
        with pytest.warns(UserWarning, match="flat extrapolation"):
            assert treasury_curve.treasury_yield(years, self.CURVE) == pytest.approx(edge, abs=1e-15)

    @pytest.mark.parametrize("years", [5, 6, 7.5, 10])
    def test_inside_the_curve_does_not_warn(self, years):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            treasury_curve.treasury_yield(years, self.CURVE)


class TestInterpYield:
    """interp_yield is the one interpolation both treasury_yield and sim.curve.curve_yield use."""

    def test_is_shared_with_sim_curve(self):
        from sim import curve as sim_curve
        assert sim_curve.interp_yield is treasury_curve.interp_yield

    def test_linear_between_points_and_flat_beyond_ends(self):
        yields, tenors = [0.04, 0.05], [1.0, 3.0]  # made-up points
        assert treasury_curve.interp_yield(yields, tenors, 2.0) == pytest.approx(0.045)
        assert treasury_curve.interp_yield(yields, tenors, 0.5) == pytest.approx(0.04)
        assert treasury_curve.interp_yield(yields, tenors, 9.0) == pytest.approx(0.05)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            treasury_curve.interp_yield([0.04], [1.0, 3.0], 2.0)

    @pytest.mark.parametrize("tenors", [[1.0, 1.0], [3.0, 1.0]])
    def test_tenors_must_be_strictly_ascending(self, tenors):
        with pytest.raises(ValueError, match="strictly ascending"):
            treasury_curve.interp_yield([0.04, 0.05], tenors, 2.0)

    def test_unsorted_curve_index_gives_the_same_yield(self):
        """treasury_yield sorts the curve, so a reversed Series reads the same yield."""
        forward = pd.Series({5: 0.0482, 7: 0.0490, 10: 0.0499})  # made-up
        reverse = forward.iloc[::-1]
        assert treasury_curve.treasury_yield(6, reverse) == pytest.approx(treasury_curve.treasury_yield(6, forward), abs=1e-15)
        assert treasury_curve.treasury_yield(6, reverse) == pytest.approx(0.0486, abs=1e-15)

    def test_duplicate_tenor_raises(self):
        dup = pd.Series([0.048, 0.049, 0.05], index=[5.0, 5.0, 10.0])  # a dict would merge the two 5s
        with pytest.raises(ValueError, match="strictly ascending"):
            treasury_curve.treasury_yield(7, dup)

    def test_spread_docstring_notes_compounding(self):
        assert "semiannual" in treasury_curve.spread.__doc__
