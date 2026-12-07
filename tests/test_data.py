"""Tests for bonds.data.load_bonds."""
from datetime import date

import pytest

from bonds import data


class TestLoadBonds:
    def test_load(self, tmp_path):
        p = tmp_path / "b.csv"
        p.write_text(" Issuer , CUSIP ,Coupon (%),Maturity Date,Price,Rating\nAAPL,037833DX5,4.375,2031-05-13,99.5,AA+\n")
        b = data.load_bonds(p)
        assert list(b.columns)[0] == "Issuer"
        assert b["Maturity Date"].iloc[0] == date(2031, 5, 13)

    def test_coupon_becomes_a_decimal(self, tmp_path):
        p = tmp_path / "b.csv"
        p.write_text("Issuer,CUSIP,Coupon (%),Maturity Date,Price,Rating\nAAPL,037833DX5,4.375,2031-05-13,99.5,AA+\n")
        b = data.load_bonds(p)
        assert "Coupon (%)" not in b.columns
        assert b["Coupon"].iloc[0] == 0.04375

    def test_percent_text_coupon(self, tmp_path):
        """"4.375%" as text reads the same as 4.375 (made-up table)."""
        p = tmp_path / "b.csv"
        p.write_text('Issuer,Coupon (%),Maturity Date\nAAPL,"4.375%",2031-05-13\nMSFT, 3.5 %,2033-11-10\n')
        b = data.load_bonds(p)
        assert b["Coupon"].tolist() == pytest.approx([0.04375, 0.035])

    def test_missing_required_columns_are_listed(self, tmp_path):
        p = tmp_path / "b.csv"
        p.write_text("Issuer,Price\nAAPL,99.5\n")
        with pytest.raises(ValueError, match=r"Coupon \(%\).*Maturity Date"):
            data.load_bonds(p)

    def test_optional_columns_may_be_absent(self, tmp_path):
        p = tmp_path / "b.csv"
        p.write_text("Coupon (%),Maturity Date\n4.5,2031-05-13\n")
        b = data.load_bonds(p)
        assert b["Coupon"].iloc[0] == pytest.approx(0.045) and "Issuer" not in b.columns

    @pytest.mark.parametrize("coupon", ["abc", "", "4.5x"])
    def test_non_numeric_coupon_names_the_row(self, tmp_path, coupon):
        p = tmp_path / "b.csv"
        p.write_text(f"Issuer,Coupon (%),Maturity Date\nAAPL,4.5,2031-05-13\nMSFT,{coupon},2033-11-10\n")
        with pytest.raises(ValueError, match="row 3"):
            data.load_bonds(p)

    def test_bad_maturity_names_the_row(self, tmp_path):
        p = tmp_path / "b.csv"
        p.write_text("Issuer,Coupon (%),Maturity Date\nAAPL,4.5,11/10/2031\n")
        with pytest.raises(ValueError, match="row 2.*YYYY-MM-DD"):
            data.load_bonds(p)
