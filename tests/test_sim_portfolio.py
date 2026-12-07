"""Tests for sim.portfolio: positions, the portfolio and building one from the bond table.

All data is synthetic: no FRED or Yahoo calls are made.
"""

import numpy as np
import pandas as pd
import pytest

from bonds.bond import Bond
from sim.portfolio import DEFAULT_SPREAD_BY_RATING, Position, SimPortfolio, portfolio_from_table, rating_key


def bond(issuer="Test Corp", maturity="2032-06-15", coupon=0.045, face=1_000_000):
    """A bond with a date maturity."""
    return Bond(issuer, coupon, maturity, face=face)


class TestPosition:
    @pytest.mark.parametrize("years", [5.0, np.int64(5)])
    def test_numeric_maturity_raises(self, years):
        with pytest.raises(ValueError, match="must be a date"):
            Position(Bond("Years Corp", 0.05, years, face=100_000), "BAA10Y")

    @pytest.mark.parametrize("spread", ["", None])
    def test_empty_spread_series_raises(self, spread):
        with pytest.raises(ValueError, match="spread_series"):
            Position(bond(), spread)

    def test_maturity_is_timestamp(self):
        assert Position(bond(), "BAA10Y").maturity == pd.Timestamp("2032-06-15")

    def test_name_is_bond_name(self):
        assert Position(bond(), "BAA10Y").name == "Test Corp 4.5% 2032"

    def test_accepts_date_maturity_from_bond_table(self):
        pos = Position(Bond("Table Corp", 0.05, pd.Timestamp("2030-01-31").date()), "AAA10Y")
        assert pos.maturity == pd.Timestamp("2030-01-31")


class TestSimPortfolio:
    def test_add_returns_position_and_keeps_order(self):
        p = SimPortfolio()
        first = p.add(bond("A Corp"), "AAA10Y")
        second = p.add(bond("B Corp"), "BAA10Y")
        assert isinstance(first, Position) and first.bond.issuer == "A Corp"
        assert [pos.name for pos in p] == [first.name, second.name]
        assert p.positions == [first, second]

    def test_constructor_takes_positions(self):
        pos = [Position(bond("A Corp"), "AAA10Y"), Position(bond("B Corp"), "BAA10Y")]
        p = SimPortfolio(pos)
        assert len(p) == 2 and list(p) == pos

    def test_len_and_iter_of_empty_portfolio(self):
        p = SimPortfolio()
        assert len(p) == 0 and list(p) == []
        assert SimPortfolio(None).positions == []

    def test_spread_series_unique_in_order(self):
        p = SimPortfolio([
            Position(bond("A Corp"), "BAA10Y"),
            Position(bond("B Corp"), "AAA10Y"),
            Position(bond("C Corp"), "BAA10Y"),
        ])
        assert p.spread_series == ["BAA10Y", "AAA10Y"]

    def test_maturity_is_latest(self):
        p = SimPortfolio([
            Position(bond("A Corp", "2028-06-15"), "AAA10Y"),
            Position(bond("B Corp", "2031-03-01"), "BAA10Y"),
            Position(bond("C Corp", "2029-01-02"), "BAA10Y"),
        ])
        assert p.maturity == pd.Timestamp("2031-03-01")

    def test_maturity_of_empty_portfolio_raises(self):
        with pytest.raises(ValueError, match="no positions"):
            _ = SimPortfolio().maturity

    def test_duplicate_names_rejected_in_constructor(self):
        with pytest.raises(ValueError, match="duplicate bond name"):
            SimPortfolio([Position(bond(), "AAA10Y"), Position(bond(), "BAA10Y")])

    def test_duplicate_names_rejected_by_add(self):
        p = SimPortfolio()
        p.add(bond(), "AAA10Y")
        with pytest.raises(ValueError, match="duplicate bond name"):
            p.add(bond(), "BAA10Y")
        assert len(p) == 1  # the rejected bond is not added

    def test_same_issuer_different_name_is_fine(self):
        p = SimPortfolio([Position(bond(coupon=0.045), "AAA10Y"), Position(bond(coupon=0.05), "AAA10Y")])
        assert len(p) == 2

    def test_add_with_numeric_maturity_raises(self):
        with pytest.raises(ValueError, match="must be a date"):
            SimPortfolio().add(Bond("Years Corp", 0.05, 5.0, face=100_000), "BAA10Y")


class TestPortfolioFromTable:
    @staticmethod
    def table(ratings):
        """A bond table with one row per rating, as load_bonds() returns it (Coupon as a decimal)."""
        return pd.DataFrame({
            "Issuer": [f"Issuer {i}" for i in range(len(ratings))],
            "CUSIP": [f"CUSIP{i}" for i in range(len(ratings))],
            "Coupon": [0.04 + 0.001 * i for i in range(len(ratings))],
            "Maturity Date": [(pd.Timestamp("2030-06-15") + pd.DateOffset(years=i)).date() for i in range(len(ratings))],
            "Rating": ratings,
        })

    @pytest.mark.parametrize("rating, spread", [
        ("AAA", "AAA10Y"), ("AA+", "AAA10Y"), ("AA-", "AAA10Y"), ("A+", "BAA10Y"), ("A-", "BAA10Y"),
        ("BBB+", "BAA10Y"), ("BBB-", "BAA10Y"), ("BBB-/Ba1", "BAA10Y"), ("BB+", "BAA10Y"), ("BB", "BAA10Y"),
    ])
    def test_rating_maps_to_spread_series(self, rating, spread):
        p = portfolio_from_table(self.table([rating]), DEFAULT_SPREAD_BY_RATING)
        assert p.positions[0].spread_series == spread

    def test_one_position_per_row_in_table_order(self):
        p = portfolio_from_table(self.table(["AAA", "BBB-", "BB+"]), DEFAULT_SPREAD_BY_RATING)
        assert [pos.bond.issuer for pos in p] == ["Issuer 0", "Issuer 1", "Issuer 2"]
        assert [pos.spread_series for pos in p] == ["AAA10Y", "BAA10Y", "BAA10Y"]

    def test_face_and_freq_passed_to_bonds(self):
        p = portfolio_from_table(self.table(["AAA"]), DEFAULT_SPREAD_BY_RATING, face=100_000, freq=1)
        b = p.positions[0].bond
        assert (b.face, b.freq) == (100_000, 1)

    def test_bond_fields_come_from_row(self):
        p = portfolio_from_table(self.table(["A-"]), DEFAULT_SPREAD_BY_RATING)
        b = p.positions[0].bond
        assert b.coupon == pytest.approx(0.04)
        assert b.maturity == pd.Timestamp("2030-06-15").date()
        assert (b.issuer, b.cusip, b.rating) == ("Issuer 0", "CUSIP0", "A-")

    @pytest.mark.parametrize("rating", ["CCC", "B-", "NR"])
    def test_unknown_rating_raises_naming_bond(self, rating):
        with pytest.raises(ValueError, match=f"{rating}.*Issuer 0"):
            portfolio_from_table(self.table([rating]), DEFAULT_SPREAD_BY_RATING)

    def test_missing_rating_raises(self):
        with pytest.raises(ValueError, match="no spread series"):
            portfolio_from_table(self.table([np.nan]), DEFAULT_SPREAD_BY_RATING)

    def test_custom_mapping_used(self):
        p = portfolio_from_table(self.table(["AAA"]), {"AAA": "TEST10Y"})
        assert p.positions[0].spread_series == "TEST10Y"

    def test_duplicate_bond_names_rejected(self):
        table = pd.concat([self.table(["AAA"]), self.table(["AAA"])], ignore_index=True)
        table["Issuer"] = "Same Issuer"
        table["Coupon"] = 0.04
        table["Maturity Date"] = pd.Timestamp("2030-06-15").date()
        with pytest.raises(ValueError, match="duplicate bond name"):
            portfolio_from_table(table, DEFAULT_SPREAD_BY_RATING)


class TestRatingKey:
    @pytest.mark.parametrize(
        ("rating", "key"),
        [("BBB-", "BBB"), ("BBB-/Ba1", "BBB"), ("AA+", "AA"), (" A ", "A"), ("AAA", "AAA")],
    )
    def test_strips_modifiers_and_split(self, rating, key):
        assert rating_key(rating) == key

    @pytest.mark.parametrize("rating", [None, float("nan")])
    def test_missing_is_none(self, rating):
        assert rating_key(rating) is None
