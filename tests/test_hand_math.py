"""Checks against hand math. The live FRED test is skipped unless LIVE_FRED=1, and needs `FRED_API_KEY` in the repo root `.env`."""
import os

import pytest

from bonds.valuation import cash_flows, present_value
from rates.treasury_curve import spread, treasury_curve, treasury_yield


def test_ten_year_5_percent_semiannual():
    # the default: 20 payments of 2.50, the last one 102.50
    cf = cash_flows(0.05, 10)
    assert len(cf) == 20 and cf["cash_flow"].iloc[0] == 2.5 and cf["cash_flow"].iloc[-1] == 102.5
    assert cf["cash_flow"].sum() == 150
    pv = (cf["cash_flow"] / (1 + 0.05 / 2) ** (2 * cf["t"])).sum()
    assert abs(pv - 100) < 1e-9, pv
    assert abs(present_value(cf, 0.05) - 100) < 1e-9


def test_ten_year_5_percent_annual():
    # 10 payments of 5, the last one 105
    cf = cash_flows(0.05, 10, freq=1)
    assert len(cf) == 10 and cf["cash_flow"].iloc[0] == 5 and cf["cash_flow"].iloc[-1] == 105
    assert cf["cash_flow"].sum() == 150
    assert abs(present_value(cf, 0.05, 1) - 100) < 1e-9


def test_off_cycle_bond():
    # 4.8 years left: first coupon in 0.3 years (semiannual) or 0.8 years (annual)
    cf_semi = cash_flows(0.05, 4.8)
    assert len(cf_semi) == 10 and abs(cf_semi["t"].iloc[0] - 0.3) < 1e-9
    assert abs(cash_flows(0.05, 4.8, freq=1)["t"].iloc[0] - 0.8) < 1e-9


def test_maturity_as_date():
    assert len(cash_flows(0.0475, "2031-10-31", today="2026-11-10")) == 10
    assert len(cash_flows(0.0475, "2031-10-31", today="2026-11-10", freq=1)) == 5


@pytest.mark.skipif(
    os.environ.get("LIVE_FRED") != "1",
    reason="live FRED call: set LIVE_FRED=1 (and FRED_API_KEY in the repo root .env) to run",
)
def test_live_fred_curve():
    curve = treasury_curve()
    print("As of", curve.attrs["as_of"], {f"{t}Y": f"{y:.2%}" for t, y in curve.items()})
    assert treasury_yield(5) == curve[5] and treasury_yield(10) == curve[10]
    assert abs(treasury_yield(6) - (curve[5] + curve[7]) / 2) < 1e-12  # halfway between 5Y and 7Y

    s = spread(0.055, 6)  # a 6-year bond yielding 5.50%
    print(f"6Y Treasury {treasury_yield(6):.3%}, spread of a 5.50% bond = {s * 1e4:.0f}bp")
