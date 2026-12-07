"""A single bond and its value and risk."""

import math

import pandas as pd

from . import accrual, risk, valuation
from .tenor import DATE_TYPES, _to_date, years_to_maturity

class Bond:
    """A bond position.

    Attributes:
        issuer: Issuer name, or None if unknown.
        coupon: Annual coupon rate as a decimal (0.05 means 5%).
        maturity: Years left as a number, or a maturity date. A date is stored as a
            `datetime.date`, so "2030-01-01" and date(2030, 1, 1) give equal bonds.
        face: Face value of the position, defaults to 100.
        freq: Coupons per year (1, 2, 4 or 12), defaults to 2. The yield compounds
            `freq` times a year.
        cusip, rating: Optional labels from the bond table.
    """

    def __init__(
        self,
        issuer: str | None,
        coupon: float,
        maturity: float | DATE_TYPES,
        face: float = 100.0,
        freq: int = 2,
        cusip: str | None = None,
        rating: str | None = None,
    ) -> None:
        """Create a bond position.

        Args:
            issuer: Issuer name, or None if unknown.
            coupon: Annual coupon rate as a decimal (0.05 means 5%).
            maturity: Years left as a number, or a maturity date.
            face: Face value of the position. A finite number of 0 or more.
            freq: Coupons per year: 1, 2, 4 or 12. The yield compounds `freq` times a year.
            cusip: CUSIP from the bond table.
            rating: Credit rating from the bond table.

        Raises:
            ValueError: If `coupon` is not a decimal between 0 and 1, `freq` is not 1,
                2, 4 or 12, `face` is not finite and 0 or more, `maturity` is a bool
                (True is not 1 year), a numeric `maturity` is negative or NaN, or a date
                `maturity` is missing or cannot be read.
        """
        self.coupon = valuation.check_coupon(coupon)
        self.freq = valuation.check_freq(freq)
        self.face = valuation.check_face(face)
        if isinstance(maturity, bool):  # bool is an int subclass: True would silently be 1 year
            raise ValueError(f"maturity must be a number of years or a date, not a bool, got {maturity!r}")
        if isinstance(maturity, valuation.NUMBER_TYPES):
            if not math.isfinite(maturity) or maturity < 0:  # rejects NaN and inf
                raise ValueError(f"maturity must be 0 or more years, got {maturity!r}")
        else:
            maturity = _to_date(maturity)  # raises ValueError for NaN, NaT and strings that are not YYYY-MM-DD

        self.issuer = issuer
        self.maturity = maturity
        self.cusip = cusip
        self.rating = rating

    @property
    def name(self) -> str:
        """A short label such as "Example Corp 4.5% 2032".

        It is built from the issuer (or "Bond" if there is none), the coupon and the
        maturity year, or the years left when `maturity` is a number.
        """
        issuer = self.issuer or "Bond"
        if isinstance(self.maturity, valuation.NUMBER_TYPES):
            due = f"{self.maturity:g}y"
        else:
            due = str(pd.Timestamp(self.maturity).year)
        return f"{issuer} {self.coupon * 100:g}% {due}"

    def __eq__(self, other: object) -> bool:
        """Return True if `other` is a Bond with the same attributes."""
        if not isinstance(other, Bond):
            return NotImplemented
        return vars(self) == vars(other)

    __hash__ = None  # a bond can be changed after it is created, so it cannot be a dict key

    def __repr__(self) -> str:
        """Return a readable description, such as `Bond('Example Corp 4.5% 2032', face=1,000,000, freq=2)`."""
        face = f"{self.face:,.0f}" if float(self.face).is_integer() else f"{self.face:,.2f}"
        return f"Bond({self.name!r}, face={face}, freq={self.freq})"

    def years_to_maturity(self, today: DATE_TYPES | None = None) -> float:
        """Return the years from `today` to maturity.

        Args:
            today: Valuation date. Defaults to the current date. Ignored when
                `maturity` is a number of years.

        Returns:
            Years left, as a float.
        """
        if isinstance(self.maturity, valuation.NUMBER_TYPES):
            return float(self.maturity)
        return years_to_maturity(self.maturity, today)

    def cash_flows(self, today: DATE_TYPES | None = None) -> pd.DataFrame:
        """Return the remaining payments, soonest first.

        Args:
            today: Valuation date, used only when `maturity` is a date.

        Returns:
            A DataFrame with columns `t` and `cash_flow`, in the units of `face`.
        """
        return valuation.cash_flows(self.coupon, self.maturity, self.face, today, self.freq)

    def value(self, discount_rate: float, today: DATE_TYPES | None = None) -> float:
        """Return the dirty price of the position.

        The dirty (full) price is the present value of all remaining payments. It
        includes accrued interest, so it differs from a quoted clean price.

        Args:
            discount_rate: Yield as a decimal, compounding `freq` times a year.
            today: Valuation date, used only when `maturity` is a date.

        Returns:
            The present value of the remaining payments, in the units of `face`.
        """
        cf = self.cash_flows(today)
        return valuation.present_value(cf, discount_rate, compounding=self.freq)

    def accrued_interest(self, today: DATE_TYPES | None = None) -> float:
        """Return the interest accrued since the last coupon, in the units of `face`.

        Uses the real coupon calendar and US 30/360 day count (see bonds.accrual).
        Zero on a coupon date and on or after maturity, and also when `today` is the
        maturity (the final payment is already paid).

        Args:
            today: Valuation date. Defaults to the current date. The maturity must be a date.

        Returns:
            The accrued interest, in the units of `face`.

        Raises:
            ValueError: If `maturity` is a number of years.
        """
        return accrual.accrued_interest(self.coupon, self.maturity, self.face, today, self.freq)

    def clean_price(self, discount_rate: float, today: DATE_TYPES | None = None) -> float:
        """Return the clean price: the dirty value less accrued interest.

        Args:
            discount_rate: Yield as a decimal, compounding `freq` times a year.
            today: Valuation date. Defaults to the current date. The maturity must be a date.

        Returns:
            The clean price, in the units of `face` (multiply by 100 / face for a quote per 100).
        """
        return self.value(discount_rate, today) - self.accrued_interest(today)

    def ytm(self, price: float, today: DATE_TYPES | None = None) -> float:
        """Return the yield that prices the position at `price`.

        Args:
            price: Dirty price of the position, in the units of `face` (the same number
                value() returns, not a clean quote; see valuation.ytm).
            today: Valuation date, used only when `maturity` is a date.

        Returns:
            The yield as a decimal.
        """
        return valuation.ytm(price, self.coupon, self.maturity, self.face, self.freq, today)

    def modified_duration(self, discount_rate: float, today: DATE_TYPES | None = None) -> float:
        """Return the modified duration.

        With a date `maturity`, the duration uses the dated cash flows (real coupon dates
        and day counts, the same flows as value()). With a number of years it uses the
        year grid of risk.modified_duration().

        Args:
            discount_rate: Yield as a decimal, compounding `freq` times a year.
            today: Valuation date, used only when `maturity` is a date.

        Returns:
            Modified duration in years. 0.0 when no payments are left (the maturity
            day or later), since there is no rate risk left to measure.
        """
        if isinstance(self.maturity, valuation.NUMBER_TYPES):
            return risk.modified_duration(self.coupon, self.maturity, discount_rate, self.freq)
        cf = self.cash_flows(today)
        if cf.empty:  # nothing to discount; duration would divide 0 by 0
            return 0.0
        return risk._modified_duration(cf, discount_rate, self.freq)  # Macaulay / (1 + y/freq)

    def dv01(self, discount_rate: float, today: DATE_TYPES | None = None, epsilon: float = 1e-4) -> float:
        """Return the price change of the position for a 1bp move in yield.

        With a date `maturity` this is the central difference of value() at the yield
        plus and minus `epsilon` (default 1bp), per 1bp, positive. With a number of years
        it is risk.dv01() on the year grid. Both use the same epsilon convention.

        Args:
            discount_rate: Yield as a decimal, compounding `freq` times a year.
            today: Valuation date, used only when `maturity` is a date.
            epsilon: Size of the yield bump used to reprice. Must be positive.

        Returns:
            DV01 in the units of `face`. 0.0 when no payments are left (the maturity
            day or later).

        Raises:
            ValueError: If `epsilon` is not positive.
        """
        if isinstance(self.maturity, valuation.NUMBER_TYPES):
            return risk.dv01(
                self.face, self.coupon, self.maturity, discount_rate, self.freq, epsilon
            )
        if not epsilon > 0:  # also catches NaN
            raise ValueError(f"epsilon must be positive, got {epsilon!r}")
        if self.cash_flows(today).empty:  # nothing left to reprice; returns 0.0, not -0.0
            return 0.0
        price_up = self.value(discount_rate + epsilon, today)
        price_down = self.value(discount_rate - epsilon, today)
        slope = (price_up - price_down) / (2 * epsilon)  # dP/dy per 1.00 of yield, negative
        return -slope * 0.0001  # DV01: price change per 1bp, positive


def bond_from_row(row: pd.Series, face: float = 100.0, freq: int = 2) -> Bond:
    """Build a bond from a row of load_bonds().

    Args:
        row: A row with `Coupon` (decimal) and `Maturity Date`, and optionally
            `Issuer`, `CUSIP` and `Rating`.
        face: Face value of the position.
        freq: Coupons per year: 1, 2, 4 or 12.

    Returns:
        The bond.

    Raises:
        ValueError: If the issuer is NaN (a blank cell in the table), or the row's
            coupon, maturity, face or freq is invalid.
    """
    issuer = row.get("Issuer")
    if issuer is not None and pd.isna(issuer):
        raise ValueError("issuer is missing (blank cell in the bond table)")
    return Bond(
        issuer=issuer,
        coupon=float(row["Coupon"]),
        maturity=row["Maturity Date"],
        face=face,
        freq=freq,
        cusip=row.get("CUSIP"),
        rating=row.get("Rating"),
    )
