# All numbers below are made up; no Bloomberg data.
"""Tests for src/sim/bloomberg.py: load and check the bond CSV, the spread source, the curve spread, the price and
credit checks, and the export formatter.

All data is made up. The CSVs are written to tmp_path inside each test.
"""

import matplotlib

matplotlib.use("Agg")  # no window; must be set before anything imports pyplot

import numpy as np
import pandas as pd
import pytest

from bonds.bond import Bond
from sim import bloomberg as bb
from sim.bloomberg import expected_columns

PREFIX = "att"
HEADER = expected_columns(PREFIX)
DAYS = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"]
PERIODS = {"p": ("2020-01-02", "2020-01-08")}


def make_row(header, date, **over):
    """One made-up CSV row for `header`. Keyword overrides replace a column; "" writes a blank (NaN)."""
    values = {"date": date, "att_px_bid": 100.0, "att_px_ask": 101.0, "att_px_last": 100.5,
              "att_ytm": 0.05, "att_zspread": 0.015, "att_cds_5y": 0.005}
    values.update(over)
    return [values.get(c, 1.0) for c in header]


def csv_text(header, rows):
    """Join a header and rows into CSV text."""
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    return "\n".join(lines) + "\n"


def write(tmp_path, text, name="bbg.csv"):
    """Write CSV text to tmp_path and return the path."""
    path = tmp_path / name
    path.write_text(text)
    return path


def frame(dates):
    """A made-up frame in the load_bond_data() layout: FIELDS columns, DatetimeIndex named date."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="date")
    return pd.DataFrame({
        "px_bid": 100.0, "px_ask": 101.0, "px_last": 100.5, "ytm": 0.05, "zspread": 0.015, "cds_5y": 0.005,
    }, index=idx, dtype=float)


# ---- load_bond_data -----------------------------------------------------------------------------------

def test_load_returns_indexed_float_frame(tmp_path):
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, d) for d in DAYS]))
    df = bb.load_bond_data(path, PREFIX, PERIODS)
    assert list(df.columns) == list(bb.FIELDS)
    assert df.index.name == "date"
    assert isinstance(df.index, pd.DatetimeIndex)
    assert len(df) == len(DAYS)
    assert df.index[0] == pd.Timestamp("2020-01-02")
    assert df["px_last"].iloc[0] == pytest.approx(100.5)
    assert all(np.issubdtype(t, np.floating) for t in df.dtypes)


def test_periods_with_extra_entries_are_accepted(tmp_path):
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, d) for d in DAYS]))
    df = bb.load_bond_data(path, PREFIX, {"p": ("2020-01-02", "2020-01-08", "made-up label", 0.1)})
    assert len(df) == len(DAYS)


def test_missing_column_is_named(tmp_path):
    header = [c for c in HEADER if c != "att_cds_5y"]
    path = write(tmp_path, csv_text(header, [make_row(header, d) for d in DAYS]))
    with pytest.raises(ValueError, match="att_cds_5y"):
        bb.load_bond_data(path, PREFIX, PERIODS)


def test_extra_column_is_named(tmp_path):
    header = HEADER + ["att_extra"]
    path = write(tmp_path, csv_text(header, [make_row(header, d) for d in DAYS]))
    with pytest.raises(ValueError, match="att_extra"):
        bb.load_bond_data(path, PREFIX, PERIODS)


def test_bad_date_format_raises(tmp_path):
    rows = [make_row(HEADER, "01/02/2020")] + [make_row(HEADER, d) for d in DAYS[1:]]
    path = write(tmp_path, csv_text(HEADER, rows))
    with pytest.raises(ValueError):
        bb.load_bond_data(path, PREFIX, PERIODS)


def test_duplicate_date_names_the_date(tmp_path):
    dates = ["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-06"]
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, d) for d in dates]))
    with pytest.raises(ValueError, match="2020-01-03"):
        bb.load_bond_data(path, PREFIX, {"p": ("2020-01-02", "2020-01-06")})


def test_descending_dates_raise(tmp_path):
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, d) for d in reversed(DAYS)]))
    with pytest.raises(ValueError):
        bb.load_bond_data(path, PREFIX, PERIODS)


def test_nan_in_required_field_names_column_and_date(tmp_path):
    rows = [make_row(HEADER, d) for d in DAYS]
    rows[2] = make_row(HEADER, "2020-01-06", att_zspread="")
    path = write(tmp_path, csv_text(HEADER, rows))
    with pytest.raises(ValueError) as err:
        bb.load_bond_data(path, PREFIX, PERIODS)
    assert "att_zspread" in str(err.value)
    assert "2020-01-06" in str(err.value)


def test_nan_in_bid_and_ask_is_allowed(tmp_path):
    rows = [make_row(HEADER, d) for d in DAYS]
    rows[1] = make_row(HEADER, "2020-01-03", att_px_bid="", att_px_ask="")
    path = write(tmp_path, csv_text(HEADER, rows))
    df = bb.load_bond_data(path, PREFIX, PERIODS)
    assert df["px_bid"].isna().sum() == 1
    assert df["px_ask"].isna().sum() == 1


def test_coverage_gap_at_start_raises(tmp_path):
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, d) for d in DAYS]))
    with pytest.raises(ValueError):
        bb.load_bond_data(path, PREFIX, {"p": ("2020-01-01", "2020-01-08")})  # data starts 2020-01-02


def test_coverage_gap_at_end_raises(tmp_path):
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, d) for d in DAYS]))
    with pytest.raises(ValueError):
        bb.load_bond_data(path, PREFIX, {"p": ("2020-01-02", "2020-01-09")})  # data ends 2020-01-08


# ---- resolve_spread_source ----------------------------------------------------------------------------

def test_missing_file_falls_back_to_proxy_with_one_line(tmp_path, capsys):
    path = tmp_path / "not_there.csv"
    assert bb.resolve_spread_source("bloomberg", path) == "proxy"
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [f"Bloomberg file {path} not found; using the proxy spread instead "
                     "(see docs/bloomberg_data.md)."]


def test_existing_file_keeps_bloomberg(tmp_path, capsys):
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, "2020-01-02")]))
    assert bb.resolve_spread_source("bloomberg", path) == "bloomberg"
    assert capsys.readouterr().out == ""


def test_proxy_source_is_returned_unchanged(tmp_path):
    path = write(tmp_path, csv_text(HEADER, [make_row(HEADER, "2020-01-02")]))
    assert bb.resolve_spread_source("proxy", path) == "proxy"


def test_unknown_source_raises(tmp_path):
    with pytest.raises(ValueError):
        bb.resolve_spread_source("ice", tmp_path / "x.csv")


# ---- align_to_market ----------------------------------------------------------------------------------

def test_align_drops_outside_and_off_calendar_days_and_counts_them(capsys):
    market = pd.DataFrame({"tsy": 0.03}, index=pd.bdate_range("2020-01-01", "2020-01-15"))
    data = frame(["2019-12-31", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-16"])  # 01-04 is a Saturday
    out = bb.align_to_market(data, market, {"p": ("2020-01-02", "2020-01-03")})
    assert list(out.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == ("Bloomberg data: 5 days; 2 outside the market data window (2020-01-01 to 2020-01-15) "
                          "and 1 inside it but not in the market calendar are dropped (not forward-filled)")
    assert len(printed) == 1  # every market day in the period has a row


def test_align_counts_market_days_missing_inside_periods(capsys):
    market = pd.DataFrame({"tsy": 0.03}, index=pd.bdate_range("2020-01-01", "2020-01-15"))
    data = frame(["2020-01-02", "2020-01-03"])
    out = bb.align_to_market(data, market, {"p": ("2020-01-06", "2020-01-15")})
    assert list(out.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]  # kept: they are in the calendar
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == "Bloomberg data: 8 market day(s) inside the periods have no Bloomberg row"


# ---- curve_spread -------------------------------------------------------------------------------------

def test_curve_spread_hand_example():
    market = pd.DataFrame({"curve_DGS5": 0.01, "curve_DGS7": 0.02},
                          index=pd.bdate_range("2023-03-01", "2023-03-03"))
    ytm = pd.Series([0.04, 0.041], index=pd.to_datetime(["2023-03-01", "2023-03-05"]))  # 03-05 is not a market day
    spr = bb.curve_spread(market, ytm, "2029-03-01", ("DGS5", "DGS7"), "spr")
    assert spr.name == "spr"
    assert spr.index.equals(market.index)
    # 2023-03-01 to 2029-03-01 is exactly 6.0 years: the curve is 0.01 + (6 - 5) / 2 * 0.01 = 0.015, so 0.04 - 0.015 = 0.025
    assert spr.loc["2023-03-01"] == pytest.approx(0.025)
    assert pd.isna(spr.loc["2023-03-02"])  # no ytm that day
    assert pd.isna(spr.loc["2023-03-03"])


# ---- accrued_interest and clean_price -----------------------------------------------------------------

def test_accrued_interest_zero_on_coupon_date_and_half_coupon_mid_period():
    bond = Bond("Test Corp", 0.05, "2029-03-01", face=100)
    assert bb.accrued_interest(bond, "2023-03-01") == pytest.approx(0.0, abs=1e-9)  # coupon date
    # 2022-12-01 is about a quarter year before the 2023-03-01 coupon, so about half a coupon (1.25 on face 100)
    assert bb.accrued_interest(bond, "2022-12-01") == pytest.approx(1.25, abs=0.05)


def test_accrued_interest_scales_with_face():
    small = Bond("Test Corp", 0.05, "2029-03-01", face=100)
    large = Bond("Test Corp", 0.05, "2029-03-01", face=1_000)
    assert bb.accrued_interest(large, "2022-12-01") == pytest.approx(10 * bb.accrued_interest(small, "2022-12-01"))


def test_clean_price_is_dirty_value_less_accrued():
    bond = Bond("Test Corp", 0.05, "2029-03-01", face=100)
    dates = pd.to_datetime(["2022-12-01", "2023-03-01"])
    out = pd.DataFrame({"value": [bond.value(0.05, d) for d in dates]}, index=dates)
    clean = bb.clean_price(out, bond)
    assert clean.name == "model_clean"
    assert clean.index.equals(out.index)
    for d, price in zip(dates, clean):
        expected = (bond.value(0.05, d) - bb.accrued_interest(bond, d)) / bond.face * 100
        assert price == pytest.approx(expected)
    assert clean.iloc[0] < out["value"].iloc[0] / bond.face * 100  # accrued interest is taken off


# ---- price_check --------------------------------------------------------------------------------------

def test_price_check_flags_big_error_and_not_small(capsys):
    bond = Bond("Test Corp", 0.05, "2029-03-01", face=100)
    dates = pd.to_datetime(["2022-12-01", "2022-12-02", "2022-12-05", "2022-12-06", "2022-12-07", "2022-12-08"])
    full = pd.DataFrame({"value": [bond.value(0.05, d) for d in dates]}, index=dates)
    model = bb.clean_price(full, bond)
    data = frame(dates)
    data["px_last"] = model.to_numpy() + np.array([0.05, 0.05, 0.05, 1.0, 1.0, 1.0])  # made-up quote errors
    results = {"A": full.iloc[:3], "B": full.iloc[3:]}

    table = bb.price_check(results, data, bond, flag_points=0.25)

    assert table.index.name == "period"
    assert table.loc["A", "n_days"] == 3
    assert table.loc["A", "mean_abs_error"] == pytest.approx(0.05, abs=1e-9)
    assert table.loc["A", "max_abs_error"] == pytest.approx(0.05, abs=1e-9)
    assert not bool(table.loc["A", "flagged"])
    assert table.loc["B", "n_days"] == 3
    assert table.loc["B", "max_abs_error"] == pytest.approx(1.0, abs=1e-9)  # errors are never clipped
    assert table.loc["B", "max_error_date"] in {"2022-12-06", "2022-12-07", "2022-12-08"}
    assert bool(table.loc["B", "flagged"])
    printed = capsys.readouterr().out
    assert "Warning: B: model clean price differs from Bloomberg PX_LAST by up to 1.000 points" in printed
    assert "Warning: A:" not in printed


# ---- credit_compare -----------------------------------------------------------------------------------

def test_credit_compare_basis_and_engine_spread():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    data = frame(dates)  # zspread 0.015, cds 0.005
    spread = pd.Series([0.01, 0.012], index=dates[:2])
    cc = bb.credit_compare(data, spread)
    assert list(cc.columns) == ["engine_spread", "zspread", "cds_5y", "basis"]
    assert cc.index.equals(data.index)
    assert cc["basis"].to_numpy() == pytest.approx(np.full(3, 0.01))
    assert cc["engine_spread"].iloc[0] == pytest.approx(0.01)
    assert cc["engine_spread"].iloc[1] == pytest.approx(0.012)
    assert pd.isna(cc["engine_spread"].iloc[2])  # the spread has no value that day; nothing is filled


# ---- format_bloomberg_export --------------------------------------------------------------------------

def export_frame():
    """A made-up Bloomberg export: 2020-01-06 has no required field, so it is a non-trading row."""
    return pd.DataFrame({
        "date": ["2020-01-03", "2020-01-02", "2020-01-06", "2020-01-07"],
        "PX_BID": [101.0, 100.0, 100.0, 99.0],
        "PX_ASK": [101.5, 100.5, np.nan, 99.5],
        "PX_LAST": [101.2, 100.2, np.nan, 99.7],
        "YLD_YTM_MID": [5.0, 4.0, np.nan, 5.5],
        "Z_SPRD_MID": [100, 90, np.nan, 110],
        "CDS_5Y": [50, 40, np.nan, 60],
    })


def test_format_scales_renames_sorts_and_drops_empty_rows():
    out = bb.format_bloomberg_export(export_frame(), PREFIX)
    assert list(out.columns) == HEADER
    assert out["date"].tolist() == ["2020-01-02", "2020-01-03", "2020-01-07"]
    assert out["att_ytm"].iloc[0] == pytest.approx(0.04)  # percent to decimal
    assert out["att_ytm"].iloc[1] == pytest.approx(0.05)
    assert out["att_zspread"].iloc[1] == pytest.approx(0.01)  # 100 bp to decimal
    assert out["att_cds_5y"].iloc[0] == pytest.approx(0.004)
    assert out["att_px_last"].iloc[0] == pytest.approx(100.2)  # prices per 100 are not scaled


def test_format_missing_export_column_raises():
    raw = export_frame().drop(columns="CDS_5Y")
    with pytest.raises(ValueError, match="CDS_5Y"):
        bb.format_bloomberg_export(raw, PREFIX)


# ---- US 30/360 accrued interest, counted back from maturity (made-up 5% semiannual bond) ---------------

def test_accrued_interest_30_360_on_coupon_dates_and_within_period():
    bond = Bond("Test Corp", 0.05, "2029-03-01", face=100, freq=2)
    assert bb.accrued_interest(bond, "2023-09-01") == pytest.approx(0.0, abs=1e-12)  # coupon date
    assert bb.accrued_interest(bond, "2023-03-01") == pytest.approx(0.0, abs=1e-12)  # coupon date
    assert bb.accrued_interest(bond, "2023-06-01") == pytest.approx(1.25, abs=1e-12)  # 90 of 180 days
    # 14 days after the 2023-03-01 coupon, on the 30/360 count: 14 / 180 of the 2.5 coupon
    assert bb.accrued_interest(bond, "2023-03-15") == pytest.approx(14 / 180 * 2.5, abs=1e-12)


# ---- format_bloomberg_export: #N/A, blanks, bad text, Excel serial dates ------------------------------

def make_export_rows(dates):
    """A made-up export with numeric fields, for the given date column values."""
    n = len(dates)
    return pd.DataFrame({
        "date": dates,
        "PX_BID": [100.0] * n,
        "PX_ASK": [101.0] * n,
        "PX_LAST": [100.5] * n,
        "YLD_YTM_MID": [5.0] * n,
        "Z_SPRD_MID": [100.0] * n,
        "CDS_5Y": [50.0] * n,
    })


def test_format_treats_na_text_and_blanks_as_nan():
    raw = make_export_rows(["2020-01-02", "2020-01-03"])
    raw["PX_BID"] = ["#N/A N/A", 100.0]
    raw["PX_ASK"] = ["", 101.0]  # a blank cell
    out = bb.format_bloomberg_export(raw, PREFIX)
    assert np.isnan(out["att_px_bid"].iloc[0])
    assert np.isnan(out["att_px_ask"].iloc[0])
    assert out["att_px_bid"].iloc[1] == pytest.approx(100.0)
    assert out["att_px_ask"].iloc[1] == pytest.approx(101.0)


def test_format_bad_text_names_column_and_value():
    raw = make_export_rows(["2020-01-02"])
    raw["YLD_YTM_MID"] = ["5,13"]  # a decimal comma: not a number
    with pytest.raises(ValueError) as err:
        bb.format_bloomberg_export(raw, PREFIX)
    assert "YLD_YTM_MID" in str(err.value)
    assert "'5,13'" in str(err.value)


def test_format_reads_numeric_excel_serial_dates():
    raw = make_export_rows([43832, 43833])  # Excel day numbers: 2020-01-02 and 2020-01-03
    out = bb.format_bloomberg_export(raw, PREFIX)
    assert out["date"].tolist() == ["2020-01-02", "2020-01-03"]


# ---- curve_spread: a NaN curve value on a day that has a yield ----------------------------------------

def test_curve_spread_names_date_when_curve_value_is_nan():
    market = pd.DataFrame({"curve_DGS5": 0.01, "curve_DGS7": [0.02, np.nan]},
                          index=pd.bdate_range("2023-03-01", "2023-03-02"))
    ytm = pd.Series([0.04, 0.04], index=market.index)
    with pytest.raises(ValueError) as err:
        bb.curve_spread(market, ytm, "2029-03-01", ("DGS5", "DGS7"), "spr")
    assert "2023-03-02" in str(err.value)
    assert "curve_DGS7" in str(err.value)


def test_curve_spread_nan_curve_value_on_a_day_without_yield_is_fine():
    market = pd.DataFrame({"curve_DGS5": 0.01, "curve_DGS7": [0.02, np.nan]},
                          index=pd.bdate_range("2023-03-01", "2023-03-02"))
    ytm = pd.Series([0.04], index=market.index[:1])  # no yield on 2023-03-02
    spr = bb.curve_spread(market, ytm, "2029-03-01", ("DGS5", "DGS7"), "spr")
    assert spr.loc["2023-03-01"] == pytest.approx(0.025)
    assert pd.isna(spr.loc["2023-03-02"])


# ---- price_check: a period with no usable day ---------------------------------------------------------

def test_price_check_warns_when_a_period_has_no_usable_day(capsys):
    bond = Bond("Test Corp", 0.05, "2029-03-01", face=100)
    dates = pd.to_datetime(["2022-12-01", "2022-12-02"])
    data = frame(dates)
    off_calendar = pd.to_datetime(["2021-06-01", "2021-06-02"])  # no Bloomberg row on these days
    empty_out = pd.DataFrame({"value": [bond.value(0.05, d) for d in off_calendar]}, index=off_calendar)
    zero_out = pd.DataFrame({"value": [0.0, 0.0]}, index=dates)  # no positive model value
    table = bb.price_check({"NoRows": empty_out, "ZeroValue": zero_out}, data, bond)
    assert table.loc["NoRows", "n_days"] == 0
    assert table.loc["ZeroValue", "n_days"] == 0
    assert not bool(table.loc["NoRows", "flagged"])
    printed = capsys.readouterr().out
    assert "Warning: NoRows: no day with a positive model value and a Bloomberg row; nothing compared." in printed
    assert "Warning: ZeroValue: no day with a positive model value and a Bloomberg row; nothing compared." in printed


# ---- street-convention checks: 30/360 accrual, coupons counted back from maturity ----------------------

def days_360_us(start, end):
    """Day count on the US (NASD) 30/360 rule, written independently of the library (no end-of-February rule)."""
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def street_clean(coupon, maturity, y, day, face=100.0):
    """Street-convention clean price per 100 of face, from a yield.

    Coupons fall on maturity minus k * 6 months (counted from maturity, so no drift). 30/360 accrual, fractional
    first period w = (days to next coupon) / 180, discounted at y / 2 per period. Clean = dirty - accrued.
    """
    mat = pd.Timestamp(maturity)
    d = pd.Timestamp(day)
    k = 0
    while mat - pd.DateOffset(months=6 * (k + 1)) > d:  # walk back to the last coupon on or before d
        k += 1
    nxt = mat - pd.DateOffset(months=6 * k)
    prv = mat - pd.DateOffset(months=6 * (k + 1))
    n = k + 1
    period = 180  # 30/360: every coupon period is 180 days (360 / freq), the same convention as the library
    accrued_days = days_360_us(prv, d)
    w = (period - accrued_days) / period
    c = coupon * face / 2
    v = 1 / (1 + y / 2)
    dirty = sum(c * v ** (j + w) for j in range(n)) + face * v ** (n - 1 + w)
    return dirty - c * accrued_days / period


def test_clean_price_on_the_day_before_a_coupon_matches_street():
    # On 2022-08-31 the 2022-09-01 coupon is still ahead, so it is in the dirty value. The 30/360 count from
    # 2022-03-01 to 2022-08-31 is 180 days, the whole period, so the full coupon has accrued: 2.5 on 100 face.
    # Clean = dirty - accrued, and the model clean price matches the street clean price.
    bond = Bond("Test Corp", 0.05, "2029-03-01", face=100)
    day = pd.Timestamp("2022-08-31")
    assert bb.accrued_interest(bond, day) == pytest.approx(2.5, abs=1e-9)
    out = pd.DataFrame({"value": [bond.value(0.05, day)]}, index=[day])
    clean = bb.clean_price(out, bond).iloc[0]
    assert clean == pytest.approx(street_clean(0.05, "2029-03-01", 0.05, day), abs=0.05)


def test_end_of_month_maturity_has_no_coupon_drift():
    bond = Bond("Test Corp", 0.05, "2029-08-31", face=100)
    # 2028-08-31 is a coupon date (maturity minus 12 months), so nothing has accrued on it
    assert bb.accrued_interest(bond, "2028-08-31") == pytest.approx(0.0, abs=1e-9)
    # from 2028-08-31 to 2028-11-30 is 90 days on 30/360 (Aug 31 counts as day 30). Accrual is coupon * days / 360,
    # so 2.5 * 90 / 180 = 1.25. It was 2.5 * 90 / 178 before: the count of the whole period was used as the
    # denominator, and that period's Feb-end rule made it 178 days. Now the denominator is 360 / freq = 180.
    assert bb.accrued_interest(bond, "2028-11-30") == pytest.approx(1.25, abs=1e-9)
    day = pd.Timestamp("2028-11-30")
    out = pd.DataFrame({"value": [bond.value(0.05, day)]}, index=[day])
    assert bb.clean_price(out, bond).iloc[0] == pytest.approx(street_clean(0.05, "2029-08-31", 0.05, day), abs=0.05)


# ---- format_bloomberg_export: fully blank trailing rows --------------------------------------------------

def test_format_drops_fully_blank_trailing_rows():
    raw = make_export_rows(["2020-01-02", "2020-01-03"])
    blank = pd.DataFrame([{c: np.nan for c in raw.columns}])  # no date and no fields at all
    raw = pd.concat([raw, blank], ignore_index=True)
    out = bb.format_bloomberg_export(raw, PREFIX)
    assert out["date"].tolist() == ["2020-01-02", "2020-01-03"]


def test_format_drops_row_with_only_cds_and_prints_count(capsys):
    raw = make_export_rows(["2020-01-02", "2020-01-03"])
    raw.loc[1, ["PX_BID", "PX_ASK", "PX_LAST", "YLD_YTM_MID", "Z_SPRD_MID"]] = np.nan  # only CDS is quoted
    out = bb.format_bloomberg_export(raw, PREFIX)
    assert out["date"].tolist() == ["2020-01-02"]
    assert ("Bloomberg export: 1 row(s) with no bond price and no yield are dropped (bond market closed)"
            in capsys.readouterr().out)


def test_dirty_value_includes_coupon_due_the_next_day():
    # cash_flows keeps a coupon until its own date, so the 2022-09-01 coupon is in the dirty value on 2022-08-31.
    bond = Bond("Test Corp", 0.05, "2029-03-01", face=100)
    day = pd.Timestamp("2022-08-31")  # the 2022-09-01 coupon is one day away and must be in the dirty value
    street_dirty = street_clean(0.05, "2029-03-01", 0.05, day) + 2.5 * days_360_us(pd.Timestamp("2022-03-01"), day) / 180
    assert bond.value(0.05, day) == pytest.approx(street_dirty, abs=0.05)
