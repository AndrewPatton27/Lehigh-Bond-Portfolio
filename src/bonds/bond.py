"""A single bond and its value and risk."""

import pandas as pd

from . import risk, valuation
from .tenor import DATE_TYPES, _to_date, years_to_maturity

class Bond:
    """A bond position.

    Attributes:
        issuer: Issuer name, or None if unknown.
        coupon: Annual coupon rate as a decimal (0.05 means 5%).
        maturity: Years left as a number, or a maturity date ("YYYY-MM-DD", date,
            datetime or Timestamp).
        face: Face value of the position, defaults to 100.
        freq: Coupons per year, defaults to 2. The yield compounds `freq` times a year.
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
            face: Face value of the position.
            freq: Coupons per year. The yield compounds `freq` times a year.
            cusip: CUSIP from the bond table.
            rating: Credit rating from the bond table.

        Raises:
            ValueError: If `coupon` is not a decimal between 0 and 1, `freq` is not
                positive, `face` or a numeric `maturity` is negative, or a date
                `maturity` cannot be read.
        """
        if isinstance(coupon, bool) or not isinstance(coupon, valuation.NUMBER_TYPES) or not 0 <= coupon <= 1:
            raise ValueError(f"coupon is a decimal between 0 and 1 (0.05 means 5%), got {coupon!r}")
        if isinstance(freq, bool) or not isinstance(freq, valuation.NUMBER_TYPES) or freq <= 0:
            raise ValueError(f"freq must be a positive number, got {freq!r}")
        if isinstance(face, bool) or not isinstance(face, valuation.NUMBER_TYPES) or face < 0:
            raise ValueError(f"face must be a number of 0 or more, got {face!r}")
        if isinstance(maturity, valuation.NUMBER_TYPES):
            if maturity < 0:
                raise ValueError(f"maturity must be 0 or more years, got {maturity!r}")
        else:
            _to_date(maturity)  # raises ValueError for a string that is not YYYY-MM-DD

        self.issuer = issuer
        self.coupon = coupon
        self.maturity = maturity
        self.face = face
        self.freq = freq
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

    def ytm(self, price: float, today: DATE_TYPES | None = None) -> float:
        """Return the yield that prices the position at `price`.

        Args:
            price: Dirty price of the position, in the units of `face`.
            today: Valuation date, used only when `maturity` is a date.

        Returns:
            The yield as a decimal.
        """
        return valuation.ytm(price, self.coupon, self.years_to_maturity(today), self.face, self.freq)

    def modified_duration(self, discount_rate: float, today: DATE_TYPES | None = None) -> float:
        """Return the modified duration.

        Args:
            discount_rate: Yield as a decimal, compounding `freq` times a year.
            today: Valuation date, used only when `maturity` is a date.

        Returns:
            Modified duration in years.
        """
        return risk.modified_duration(self.coupon, self.years_to_maturity(today), discount_rate, self.freq)

    def dv01(self, discount_rate: float, today: DATE_TYPES | None = None, epsilon: float = 1e-4) -> float:
        """Return the price change of the position for a 1bp move in yield.

        Args:
            discount_rate: Yield as a decimal, compounding `freq` times a year.
            today: Valuation date, used only when `maturity` is a date.
            epsilon: Size of the yield bump used to reprice. Must be positive.

        Returns:
            DV01 in the units of `face`.

        Raises:
            ValueError: If `epsilon` is not positive.
        """
        return risk.dv01(
            self.face, self.coupon, self.years_to_maturity(today), discount_rate, self.freq, epsilon
        )


def bond_from_row(row: pd.Series, face: float = 100.0, freq: int = 2) -> Bond:
    """Build a bond from a row of load_bonds().

    Args:
        row: A row with `Coupon` (decimal) and `Maturity Date`, and optionally
            `Issuer`, `CUSIP` and `Rating`.
        face: Face value of the position.
        freq: Coupons per year.

    Returns:
        The bond.
    """
    return Bond(
        issuer=row.get("Issuer"),
        coupon=float(row["Coupon"]),
        maturity=row["Maturity Date"],
        face=face,
        freq=freq,
        cusip=row.get("CUSIP"),
        rating=row.get("Rating"),
    )
