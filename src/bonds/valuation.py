"""Bond cash flows, present value, price and yield to maturity.

Conventions:
    coupon: Annual rate as a decimal (0.05 means 5%).
    yields and spreads: Decimals (0.0488 means 4.88%).
    time: Years.
    face: Defaults to 100.
    freq: Coupons per year, defaults to 2 (US Treasuries pay semiannually).
    price: A dirty price per `face` (per 100 of face only when face is 100).
"""


from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .tenor import DATE_TYPES, _to_date, years_between

# int and float, plus their numpy versions: a plain number, not a date or a string
NUMBER_TYPES = (int, float, np.integer, np.floating)
TRADING_DAYS = 252  # used to annualize daily returns
VALID_FREQ = (1, 2, 4, 12)  # annual, semiannual, quarterly, monthly; all divide 12 so month steps are whole


def check_freq(freq: object) -> int:
    """Return `freq` as an int if it is 1, 2, 4 or 12.

    Args:
        freq: Coupons per year.

    Returns:
        The same value as a Python int.

    Raises:
        ValueError: If `freq` is a bool, not an integer, or not one of 1, 2, 4, 12.
    """
    # bool is an int subclass, so reject it first; 2.0 is not an int and is rejected too
    if isinstance(freq, bool) or not isinstance(freq, (int, np.integer)) or freq not in VALID_FREQ:
        raise ValueError(f"freq must be 1, 2, 4 or 12 (coupons per year), got {freq!r}")
    return int(freq)


def check_coupon(coupon: object) -> float:
    """Return `coupon` if it is a finite decimal in [0, 1].

    Args:
        coupon: Annual coupon rate as a decimal (0.05 means 5%).

    Returns:
        The same value.

    Raises:
        ValueError: If `coupon` is not a number, is NaN, or is outside [0, 1].
    """
    # written as "not in range" so NaN fails too
    if isinstance(coupon, bool) or not isinstance(coupon, NUMBER_TYPES) or not 0 <= coupon <= 1:
        raise ValueError(f"coupon is a decimal between 0 and 1 (0.05 means 5%), got {coupon!r}")
    return coupon


def check_face(face: object) -> float:
    """Return `face` if it is a finite number of 0 or more.

    Args:
        face: Face value of the position. None is not allowed.

    Returns:
        The same value.

    Raises:
        ValueError: If `face` is not a finite number of 0 or more.
    """
    if isinstance(face, bool) or not isinstance(face, NUMBER_TYPES) or not np.isfinite(face) or face < 0:
        raise ValueError(f"face must be a finite number of 0 or more, got {face!r}")
    return face


def is_end_of_month(day: DATE_TYPES) -> bool:
    """Return True if `day` is the last day of its month (Feb 28 or 29, Apr 30, Aug 31, ...).

    Args:
        day: A date-like value, see tenor.DATE_TYPES.

    Returns:
        True if the next day falls in a different month.
    """
    ts = pd.Timestamp(_to_date(day))
    return (ts + pd.Timedelta(days=1)).month != ts.month


def coupon_date(maturity: DATE_TYPES, k: int, freq: int) -> date:
    """Return the k-th coupon date counted back from a dated maturity (k = 0 is maturity).

    Each date is maturity minus k * (12 / freq) months, counted from maturity and not
    chained, so a day-of-month does not drift. If the maturity is the last day of its
    month, every coupon date is also the last day of its month: a 2029-02-28 maturity
    pays on 2028-08-31, not 2028-08-28.

    Args:
        maturity: The maturity date.
        k: How many coupon periods back from maturity, 0 or more.
        freq: Coupons per year: 1, 2, 4 or 12 (already checked).

    Returns:
        The coupon date as a `datetime.date`.
    """
    mat = pd.Timestamp(_to_date(maturity))
    d = mat - pd.DateOffset(months=k * (12 // freq))  # from maturity, so no drift
    if is_end_of_month(mat):
        d = d + pd.offsets.MonthEnd(0)  # month-end maturity: every coupon falls on a month-end
    return d.date()


def cash_flows(
    coupon: float,
    maturity: float | DATE_TYPES,
    face: float = 100.0,
    today: DATE_TYPES | None = None,
    freq: int = 2,
) -> pd.DataFrame:
    """Return a bond's remaining payments, soonest first.

    With a numeric `maturity`, coupon dates are counted back from maturity in
    1/freq-year steps, so the first coupon can fall less than 1/freq years from
    today. With a date `maturity`, the coupon dates are the real calendar dates
    (see coupon_date()): maturity minus k * (12 / freq) months for k = 0, 1, 2, ...,
    each counted from maturity (not chained). If the maturity is the last day of its
    month, every coupon date is the last day of its month (a 2029-02-28 maturity
    pays on 2028-08-31). Coupons on or before `today` are dropped, and so is the
    maturity itself when it is `today`: the final payment is then already paid, so
    no rows are returned (a bond on its maturity day is worth 0). Otherwise the last
    payment includes the principal.

    Args:
        coupon: Annual coupon rate as a decimal (0.05 means 5%).
        maturity: Years left as a number, or a maturity date ("YYYY-MM-DD",
            date, datetime or Timestamp).
        face: Face value; amounts are per `face`. Must be a finite number of 0 or more.
        today: Reference date, used only when `maturity` is a date. Defaults to
            the current date.
        freq: Coupons per year: 1, 2, 4 or 12.

    Returns:
        A DataFrame with columns `t` (years to each payment; for a date maturity,
        years_between(today, payment date)) and `cash_flow` (amount paid, in the
        units of `face`).

    Raises:
        ValueError: If `maturity` is a bool, NaN, a date before `today`, or a negative
            number of years, if `coupon` is not a decimal in [0, 1], if `face` is
            not finite and 0 or more, or if `freq` is not 1, 2, 4 or 12.

    Note:
        The first payment is a full coupon with no accrued interest removed, so
        present_value() of these flows is the dirty price between coupon dates.

    Example:
        cash_flows(0.05, 2) pays 2.5 at 0.5, 1.0 and 1.5 years and 102.5 at 2.0.
        cash_flows(0.05, 2, freq=1) pays 5 at 1.0 years and 105 at 2.0.
    """
    coupon = check_coupon(coupon)
    face = check_face(face)
    freq = check_freq(freq)  # freq divides below

    if isinstance(maturity, bool):  # bool is an int subclass: True would be 1 year
        raise ValueError(f"maturity must be a number of years or a date, not a bool, got {maturity!r}")
    if isinstance(maturity, NUMBER_TYPES):
        # NUMBER_TYPES includes numpy numbers, so np.int64 counts as years, not as a date.
        if not np.isfinite(maturity) or maturity < 0:
            raise ValueError(f"maturity must be 0 or more years, got {maturity!r}")
        return _years_cash_flows(coupon, maturity, face, freq)
    return _dated_cash_flows(coupon, maturity, face, today, freq)


def _years_cash_flows(coupon: float, years: float, face: float, freq: int) -> pd.DataFrame:
    """Cash flows for a maturity given as years left (dates are counted in 1/freq steps)."""
    step = 1 / freq

    # Round first so float noise (10.0 * 2 = 19.999...) does not add a payment.
    n = int(np.ceil(round(years * freq, 9)))
    n = max(n, 1)  # years=0 still pays the last coupon and principal

    # Count back from maturity, e.g. 4.8 years: 4.8, 4.3, ..., 0.3 (next coupon).
    times = years - step * np.arange(n)[::-1]
    flows = np.full(n, face * coupon / freq)
    flows[-1] += face  # principal is repaid with the last coupon

    return pd.DataFrame({"t": times, "cash_flow": flows})


def _dated_cash_flows(
    coupon: float, maturity: DATE_TYPES, face: float, today: DATE_TYPES | None, freq: int
) -> pd.DataFrame:
    """Cash flows on the real coupon calendar of a dated maturity."""
    maturity_date = _to_date(maturity)  # raises ValueError for NaN, NaT and unreadable strings
    today_date = date.today() if today is None else _to_date(today)
    if maturity_date < today_date:
        raise ValueError(f"Bond matured {(today_date - maturity_date).days} days before {today_date}.")

    dates: list[date] = []
    k = 0
    while True:
        # coupon_date() counts each date from maturity (month-end safe). A date on or before today is paid,
        # so the maturity is dropped too when it is today: its final payment is already paid.
        scheduled = coupon_date(maturity_date, k, freq)
        if scheduled <= today_date:
            break
        dates.append(scheduled)
        k += 1
    dates.reverse()  # soonest first
    if not dates:  # maturity is today: nothing is left to pay
        return pd.DataFrame({"t": np.array([], dtype=float), "cash_flow": np.array([], dtype=float)})

    times = np.array([years_between(today_date, d) for d in dates], dtype=float)
    flows = np.full(len(dates), face * coupon / freq)
    flows[-1] += face  # principal is repaid with the last coupon
    return pd.DataFrame({"t": times, "cash_flow": flows})


def bond_price(
    face_value: float, coupon_rate: float, years: float, discount_rate: float, freq: int = 2
) -> float:
    """Value a bond from scalar numbers (years left, not a date).

    Args:
        face_value: Face value of the position.
        coupon_rate: Annual coupon as a decimal (0.05 means 5%).
        years: Years left, fractional allowed. Scalars only: use Bond.value()
            for a bond with a maturity date.
        discount_rate: Yield as a decimal. Compounds `freq` times a year.
        freq: Coupons per year: 1, 2, 4 or 12. Defaults to 2.

    Returns:
        The dirty price of the position, in the units of `face_value`.

    Raises:
        TypeError: If `face_value` is not a number.
        ValueError: If `coupon_rate` is not a decimal in [0, 1], or `freq` is invalid.
    """
    if isinstance(face_value, bool) or not isinstance(face_value, NUMBER_TYPES):
        raise TypeError(f"face_value must be a number, got {type(face_value).__name__}")
    cf = cash_flows(coupon_rate, years, face=face_value, freq=freq)
    return present_value(cf, discount_rate, compounding=freq)

def present_value(cf: pd.DataFrame, yield_to_maturity: float, compounding: int = 2) -> float:
    """Discount cash flows to today and sum them: the bond's dirty price.

    This is the bond price formula

        P = C / (1 + y/m)^1 + C / (1 + y/m)^2 + ... + (C + F) / (1 + y/m)^N

    where C is the coupon paid each period, F is the face value repaid with the
    last coupon, y is the yield, m is the compounding frequency and N is the
    number of periods. Each term is one payment divided by its discount factor.

    Args:
        cf: DataFrame from cash_flows() with `t` and `cash_flow` columns.
        yield_to_maturity: Yield as a scalar decimal (0.05 means 5%).
        compounding: Yield compounding per year (1 annual, 2 semiannual,
            4 quarterly, 12 monthly). This is separate from the coupon
            frequency set by cash_flows(freq=...). Must be a number, not a bool.

    Returns:
        The price P: the sum of every payment's present value.

    Raises:
        ValueError: If `compounding` is not a positive number, or if
            `yield_to_maturity <= -compounding` (the discount factor is not defined).
    """
    if isinstance(compounding, bool) or not isinstance(compounding, NUMBER_TYPES) or compounding <= 0:
        raise ValueError(f"compounding must be a positive number, got {compounding!r}")
    if yield_to_maturity <= -compounding:  # 1 + yield_to_maturity / compounding would be 0 or less
        raise ValueError(f"yield must be above -{compounding} for {compounding}x compounding, got {yield_to_maturity!r}")

    t = cf["t"].to_numpy(dtype=float)  # when each payment arrives, in years
    payments = cf["cash_flow"].to_numpy(dtype=float)  # C each period, plus F in the last one

    periods = compounding * t  # k: the number of compounding periods until each payment
    period_yield = yield_to_maturity / compounding  #  y/m
    discount_factors = 1 / (1 + period_yield) ** periods  # 1 / (1 + y/m)^k

    present_values = payments * discount_factors  # each payment's value today
    return float(present_values.sum())  # P


def ytm(
    price: float,
    coupon: float,
    years: float | DATE_TYPES,
    face: float = 100,
    freq: int = 2,
    today: DATE_TYPES | None = None,
) -> float:
    """Return the yield that prices the bond at `price`.

    `price` is the dirty price (the full price with accrued interest, the same
    number that present_value() returns), in the units of `face`: for
    face=100_000 pass about 98_500, not 98.5.

    Args:
        price: Dirty price of the position, in the units of `face`.
        coupon: Annual coupon as a decimal (0.05 means 5%).
        years: Years left (a number), or a maturity date used with `today`.
        face: Face value of the position. Must be positive.
        freq: Coupons per year: 1, 2, 4 or 12. The yield compounds `freq` times a year.
        today: Valuation date, used only when `years` is a date.

    Returns:
        The yield as a decimal.

    Raises:
        ValueError: If `price` divided by `face` is outside [0.2, 2.0] (wrong
            units, or no price), if `face` is not positive, if no payments are left
            (the maturity is today or earlier), or if no yield between
            -99.99% and 10000% gives that price.
    """
    coupon = check_coupon(coupon)
    face = check_face(face)
    freq = check_freq(freq)
    if not np.isfinite(price) or face <= 0 or not 0.2 <= price / face <= 2.0:
        ratio = price / face if face else float("nan")
        raise ValueError(
            f"price must be the dirty price in the units of face (price/face between 0.2 and 2.0), "
            f"got price {price!r} for face {face!r} (ratio {ratio:.4g}); "
            f"e.g. face=100_000 needs about 98_500, not 98.5"
        )

    cf = cash_flows(coupon, years, face=face, today=today, freq=freq)  # built once, reused by every iteration
    if cf.empty:  # the last payment is already paid, so no yield can reprice the bond
        raise ValueError("no payments left after today: the bond has matured, so it has no yield")

    def price_difference(discount_rate: float) -> float:
        """Model price minus target price at `discount_rate`."""
        return present_value(cf, discount_rate, compounding=freq) - price

    try:
        return brentq(price_difference, -0.9999, 100)
    except ValueError:
        raise ValueError(f"no yield between -99.99% and 10000% gives price {price!r}") from None


def sharpe_ratio(out: pd.DataFrame, column: str) -> float:
    """Return the annualized Sharpe ratio of a cumulative P&L column.

    Each day's return is its P&L divided by the bond's value at the start of the
    day. The risk-free return for the same period, using years_between(), is subtracted. Futures
    margin and financing are ignored, so portfolios with the same bond use the
    same capital.

    Args:
        out: A DataFrame indexed by date with `value` (the bond's $ value), `rf`
            (the annual risk-free rate as a decimal) and the cumulative P&L column.
        column: The name of the cumulative P&L column, such as `"hedged"`.

    Returns:
        The mean daily excess return divided by its standard deviation, times
        the square root of TRADING_DAYS. NaN (with no warning) when the standard
        deviation of the excess returns is 0 (up to float noise) or there are fewer
        than two returns, since the ratio is then undefined.
    """
    capital = out["value"].shift(1)
    dates = out.index
    years = pd.Series([np.nan] + [years_between(a, b) for a, b in zip(dates[:-1], dates[1:])], index=dates)
    rf_return = out["rf"].shift(1) * years  # the annual risk-free rate over the years since the previous row
    excess = (out[column].diff() / capital - rf_return).dropna()
    std = excess.std()
    # Identical returns can leave float noise in std (about 1e-18), so compare with the return size.
    # This also catches NaN (fewer than two returns).
    if not std > 1e-12 * excess.abs().max():
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))
