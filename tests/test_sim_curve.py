"""Tests for sim.curve: the curve tenors, the checks on the curve ids, and interpolation.

No data is downloaded: the curve is given as plain numbers.
"""

import pytest

from sim.curve import CURVE_TENORS, DEFAULT_CURVE, check_curve, curve_columns, curve_yield


class TestCurveTenors:
    def test_default_curve_ids_are_known_and_sorted_by_tenor(self):
        tenors = [CURVE_TENORS[sid] for sid in DEFAULT_CURVE]
        assert tenors == sorted(tenors)
        assert DEFAULT_CURVE[0] == "DGS3MO" and DEFAULT_CURVE[-1] == "DGS30"

    def test_one_month_tenor_is_a_twelfth(self):
        assert CURVE_TENORS["DGS1MO"] == pytest.approx(1 / 12)


class TestCurveColumns:
    def test_names_have_curve_prefix_in_order(self):
        assert curve_columns(["DGS2", "DGS5"]) == ("curve_DGS2", "curve_DGS5")

    def test_default_curve_names(self):
        assert curve_columns(DEFAULT_CURVE)[5] == "curve_DGS5"
        assert len(curve_columns(DEFAULT_CURVE)) == len(DEFAULT_CURVE)


class TestCheckCurve:
    def test_sorts_by_tenor(self):
        assert check_curve(["DGS10", "DGS2", "DGS3MO"]) == ("DGS3MO", "DGS2", "DGS10")

    def test_removes_duplicates_keeping_first(self):
        assert check_curve(["DGS10", "DGS2", "DGS10"]) == ("DGS2", "DGS10")

    def test_default_curve_unchanged(self):
        assert check_curve(DEFAULT_CURVE) == DEFAULT_CURVE

    def test_unknown_id_raises(self):
        with pytest.raises(ValueError, match="DGS99"):
            check_curve(["DGS2", "DGS99"])

    @pytest.mark.parametrize("ids", [[], ["DGS5"], ["DGS5", "DGS5"]])
    def test_fewer_than_two_ids_raises(self, ids):
        with pytest.raises(ValueError, match="at least two"):
            check_curve(ids)

    def test_single_string_raises(self):
        with pytest.raises(ValueError, match="not the string"):
            check_curve("DGS5")


class TestCurveYield:
    YIELDS = [0.04, 0.045, 0.05]
    TENORS = [1.0, 5.0, 10.0]

    def test_exact_tenor_point(self):
        assert curve_yield(self.YIELDS, self.TENORS, 5.0) == pytest.approx(0.045)

    def test_between_points_is_linear(self):
        # halfway between 1y (4.0%) and 5y (4.5%) is 3y at 4.25%
        assert curve_yield(self.YIELDS, self.TENORS, 3.0) == pytest.approx(0.0425)

    def test_between_later_points_is_linear(self):
        # 7.5y is halfway between 5y (4.5%) and 10y (5.0%)
        assert curve_yield(self.YIELDS, self.TENORS, 7.5) == pytest.approx(0.0475)

    def test_below_shortest_tenor_is_flat(self):
        assert curve_yield(self.YIELDS, self.TENORS, 0.5) == pytest.approx(0.04)

    def test_above_longest_tenor_is_flat(self):
        assert curve_yield(self.YIELDS, self.TENORS, 30.0) == pytest.approx(0.05)

    @pytest.mark.parametrize("years", [0.0, -1.0])
    def test_zero_or_negative_years_gives_shortest_yield(self, years):
        assert curve_yield(self.YIELDS, self.TENORS, years) == pytest.approx(0.04)

    def test_returns_float(self):
        assert isinstance(curve_yield(self.YIELDS, self.TENORS, 2.0), float)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            curve_yield(self.YIELDS[:2], self.TENORS, 3.0)

    @pytest.mark.parametrize("tenors", [[1.0, 1.0, 10.0], [5.0, 1.0, 10.0], [1.0, 10.0, 5.0]])
    def test_tenors_not_strictly_ascending_raises(self, tenors):
        with pytest.raises(ValueError, match="strictly ascending"):
            curve_yield(self.YIELDS, tenors, 3.0)
