"""Accrued interest on the real coupon calendar, US 30/360 day count.

The coupon dates are the same ones cash_flows() uses for a date maturity: maturity minus
k * (12 / freq) months for k = 0, 1, 2, ..., each counted from maturity (not chained), so
end-of-month maturities do not drift.
"""

from datetime import date

import pandas as pd

from .tenor import DATE_TYPES, _to_date
from .valuation import NUMBER_TYPES, check_freq, coupon_date, is_end_of_month


def _is_last_day_of_february(day: pd.Timestamp) -> bool:
    """Return True if the date is the last day of February (used by the US 30/360 rule).

    Args:
        day: The date to test.

    Returns:
        True if the next day falls in March.
    """
    return day.month == 2 and (day + pd.Timedelta(days=1)).month == 3


def days_360_us(start: DATE_TYPES, end: DATE_TYPES, end_of_month: bool = False) -> int:
    """Count days between two dates on the US (NASD) 30/360 convention.

    Every month is taken as 30 days, with the adjustments of the US rule for days 31
    and, for an end-of-month bond only, the end-of-February rules.

    Args:
        start: The earlier date.
        end: The later date.
        end_of_month: True for a bond whose maturity is the last day of its month. Only then
            does a date on the last day of February count as day 30 (both dates on the last
            day of February, or the start only). A bond that is not end-of-month uses the
            plain day numbers, so Feb 28 to Mar 1 is 3 days, not 1.

    Returns:
        The day count, an integer (zero if the dates are equal).
    """
    start_ts, end_ts = pd.Timestamp(_to_date(start)), pd.Timestamp(_to_date(end))
    d1, d2 = start_ts.day, end_ts.day
    if end_of_month and _is_last_day_of_february(start_ts) and _is_last_day_of_february(end_ts):
        d2 = 30
    if end_of_month and _is_last_day_of_february(start_ts):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return 360 * (end_ts.year - start_ts.year) + 30 * (end_ts.month - start_ts.month) + (d2 - d1)


def coupon_dates_around(maturity: DATE_TYPES, day: DATE_TYPES, freq: int) -> tuple[date, date]:
    """Return the coupon dates on either side of `day`.

    The next coupon is the first scheduled date strictly after `day`; the previous one is
    the scheduled date before it. A coupon falling on `day` counts as already paid, so
    `day` is then the previous coupon and the accrual is 0. The dates are the ones
    cash_flows() pays on (valuation.coupon_date()), including the month-end rule.

    Args:
        maturity: The maturity date. Must be after `day`.
        day: The date to bracket.
        freq: Coupons per year: 1, 2, 4 or 12.

    Returns:
        (previous coupon date, next coupon date).

    Raises:
        ValueError: If `maturity` is not after `day`.
    """
    mat = _to_date(maturity)
    when = pd.Timestamp(_to_date(day)).date()
    if mat <= when:
        raise ValueError(f"maturity {mat} must be after {when}")
    check_freq(freq)
    k = 0  # k = 0 is the maturity, the last coupon date
    while coupon_date(mat, k + 1, freq) > when:
        k += 1
    return coupon_date(mat, k + 1, freq), coupon_date(mat, k, freq)


def accrued_interest(
    coupon: float, maturity: DATE_TYPES, face: float, today: DATE_TYPES | None, freq: int
) -> float:
    """Return the interest accrued since the last coupon, in the units of `face`.

    Accrual is coupon * face * days / 360, where `days` is the US 30/360 day count from
    the previous coupon date to `today`. Equivalently, the share of the period is
    days / (360 / freq), so a full coupon period is 360 / freq days (180 for a
    semiannual bond). The 30/360 count of the period itself is not used. On a coupon
    date the accrual is 0; on or after maturity it is 0 too.

    The end-of-February rules of 30/360 apply only to an end-of-month bond (maturity on
    the last day of its month). Example, a 6% semiannual bond maturing 2029-08-28
    (3 per 100 coupon) accrued on 2027-03-28: the previous coupon is 2027-02-28, and
    the 30/360 count is 30 days (Feb 28 to Mar 28 is one month). So the accrual is
    3 * 30 / 180 = 0.5 per 100 of face.

    Args:
        coupon: Annual coupon rate as a decimal (0.05 means 5%).
        maturity: Maturity date. Accrual needs the real calendar, so a number of years
            is not accepted.
        face: Face value of the position.
        today: Valuation date. Defaults to the current date.
        freq: Coupons per year: 1, 2, 4 or 12.

    Returns:
        The accrued interest, in the units of `face`. Never more than one full coupon.

    Raises:
        ValueError: If `maturity` is a number of years or cannot be read as a date, or if
            `freq` is not 1, 2, 4 or 12.
    """
    if isinstance(maturity, NUMBER_TYPES) and not isinstance(maturity, bool):
        raise ValueError("accrued interest needs a maturity date, not a number of years")
    freq = check_freq(freq)
    mat = _to_date(maturity)
    day = date.today() if today is None else _to_date(today)
    if day >= mat:
        return 0.0
    end_of_month = is_end_of_month(mat)  # the end-of-February rules apply only to these bonds
    prv, _ = coupon_dates_around(mat, day, freq)
    days = days_360_us(prv, day, end_of_month=end_of_month)
    share = days / (360 / freq)  # fraction of the coupon period, 360 / freq days long
    share = min(max(share, 0.0), 1.0)
    return float(coupon * face / freq * share)
