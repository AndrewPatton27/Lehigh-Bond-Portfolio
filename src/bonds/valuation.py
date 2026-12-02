"""Bond cash flows, present value, price and yield to maturity.

Conventions:
    coupon: Annual rate as a decimal (0.05 means 5%).
    yields and spreads: Decimals (0.0488 means 4.88%).
    time: Years.
    face: Defaults to 100.
    freq: Coupons per year, defaults to 2 (US Treasuries pay semiannually).
"""


import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .tenor import DATE_TYPES, years_between, years_to_maturity

# int and float, plus their numpy versions: a plain number, not a date or a string
NUMBER_TYPES = (int, float, np.integer, np.floating)
TRADING_DAYS = 252  # used to annualize daily returns

def cash_flows(
    coupon: float,
    maturity: float | DATE_TYPES,
    face: float | None = 100.0,
    today: DATE_TYPES | None = None,
    freq: int = 2,
) -> pd.DataFrame:
    """Return a bond's remaining payments, soonest first.

    Coupon dates are counted back from maturity in 1/freq-year steps, so the
    first coupon can fall less than 1/freq years from today. The last payment
    includes the principal.

    Args:
        coupon: Annual coupon rate as a decimal (0.05 means 5%).
        maturity: Years left as a number, or a maturity date ("YYYY-MM-DD",
            date, datetime or Timestamp) converted with years_to_maturity.
        face: Face value; amounts are per `face`. None is treated as 0.
        today: Reference date, used only when `maturity` is a date.
        freq: Coupons per year (1 annual, 2 semiannual, 4 quarterly, 12 monthly).

    Returns:
        A DataFrame with columns `t` (years to each payment) and
        `cash_flow` (amount paid, in the units of `face`).

    Raises:
        ValueError: If `maturity` is a date in the past or a negative number
            of years, if `coupon` is negative or above 1, or if `freq` is not
            positive.

    Note:
        The first payment is a full coupon with no accrued interest removed, so
        present_value() of these flows is the dirty price between coupon dates.

    Example:
        cash_flows(0.05, 2) pays 2.5 at 0.5, 1.0 and 1.5 years and 102.5 at 2.0.
        cash_flows(0.05, 2, freq=1) pays 5 at 1.0 years and 105 at 2.0.
    """
    if face is None:
        face = 0
    if isinstance(freq, bool) or not isinstance(freq, NUMBER_TYPES) or freq <= 0:
        raise ValueError(f"freq must be a positive number, got {freq!r}")  # freq divides below
    if coupon < 0 or coupon > 1:
        raise ValueError(f"coupon is a decimal between 0 and 1 (0.05 means 5%), got {coupon!r}")

    # NUMBER_TYPES includes numpy numbers, so np.int64 counts as years, not as a date.
    years = maturity if isinstance(maturity, NUMBER_TYPES) else years_to_maturity(maturity, today)
    if years < 0:
        raise ValueError(f"maturity must be 0 or more years, got {years!r}")
    step = 1 / freq

    # Round first so float noise (10.0 * 2 = 19.999...) does not add a payment.
    n = int(np.ceil(round(years * freq, 9)))
    n = max(n, 1)  # years=0 still pays the last coupon and principal

    # Count back from maturity, e.g. 4.8 years: 4.8, 4.3, ..., 0.3 (next coupon).
    times = years - step * np.arange(n)[::-1]
    flows = np.full(n, face * coupon / freq)
    flows[-1] += face  # principal is repaid with the last coupon

    return pd.DataFrame({"t": times, "cash_flow": flows})

def bond_price(
    face_value: float, coupon_rate: float, years: float, discount_rate: float, freq: int = 2
) -> float:
    """Value a bond from numbers.

    Args:
        face_value: Face value of the position.
        coupon_rate: Annual coupon as a decimal (0.05 means 5%).
        years: Years left, fractional allowed.
        discount_rate: Yield as a decimal. Compounds `freq` times a year.
        freq: Coupons per year. Defaults to 2.

    Returns:
        The dirty price of the position, in the units of `face_value`.

    Raises:
        TypeError: If `face_value` is not a number.
        ValueError: If `coupon_rate` is above 1 (percent passed as a decimal).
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
        yield_to_maturity: Yield as a decimal (0.05 means 5%).
        compounding: Yield compounding per year (1 annual, 2 semiannual,
            4 quarterly, 12 monthly). This is separate from the coupon
            frequency set by cash_flows(freq=...).

    Returns:
        The price P: the sum of every payment's present value.

    Raises:
        ValueError: If `compounding` is not a positive number, or if
            `yield_to_maturity <= -compounding` (the discount factor is not defined).
    """
    if not isinstance(compounding, NUMBER_TYPES) or compounding <= 0:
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


def ytm(price: float, coupon: float, years: float, face: float = 100, freq: int = 2) -> float:
    """Return the yield that prices the bond at `price`.

    Args:
        price: Dirty price of the position, in the units of `face`.
        coupon: Annual coupon as a decimal (0.05 means 5%).
        years: Years left, fractional allowed.
        face: Face value of the position.
        freq: Coupons per year, and yield compounding per year.

    Returns:
        The yield as a decimal.

    Raises:
        ValueError: If `price` is not positive, or no yield between -99.99% and
            10000% gives that price.
    """
    if price <= 0:
        raise ValueError(f"price must be positive, got {price!r}")

    cf = cash_flows(coupon, years, face=face, freq=freq)  # built once, reused by every iteration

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
        the square root of TRADING_DAYS.
    """
    capital = out["value"].shift(1)
    dates = out.index
    years = pd.Series([np.nan] + [years_between(a, b) for a, b in zip(dates[:-1], dates[1:])], index=dates)
    rf_return = out["rf"].shift(1) * years  # the annual risk-free rate over the years since the previous row
    excess = (out[column].diff() / capital - rf_return).dropna()
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))
