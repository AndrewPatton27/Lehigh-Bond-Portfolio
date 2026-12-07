"""The bonds the hedge simulation holds, each with the spread series that prices it.

A portfolio can be built by hand with `SimPortfolio.add()`, or from the bond table
with `portfolio_from_table()`.
"""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

import pandas as pd

from bonds.bond import Bond, bond_from_row
from bonds.valuation import NUMBER_TYPES

# FRED's Moody's Aaa and Baa spreads over the 10-year Treasury have full history. The ICE BofA rating
# OAS series (BAMLC0A1CAAA, BAMLC0A2CAA, BAMLC0A3CA, BAMLC0A4CBBB, BAMLH0A1HYBB) match ratings better,
# but FRED keeps only 3 years of them since April 2026. This mapping is a placeholder, not a project decision.
# Caveats (placeholder, not a project decision):
# - AAA10Y and BAA10Y are Moody's seasoned long-dated Aaa/Baa yields minus the 10-year Treasury (DGS10).
#   With curve_series set, the spread is added to the Treasury curve at each bond's remaining maturity;
#   without it, the spread is added to the futures' Treasury series (DGS5 for ZF), which mixes maturities.
#   Either way the spread is one number per day for every maturity (a flat credit term structure).
# - Mapping A to Baa overstates A spreads.
# - Mapping BB to Baa understates high-yield spreads.
DEFAULT_SPREAD_BY_RATING = {
    "AAA": "AAA10Y",
    "AA": "AAA10Y",
    "A": "BAA10Y",
    "BBB": "BAA10Y",
    "BB": "BAA10Y",
}


@dataclass
class Position:
    """A bond held in the simulation and the spread series that prices it.

    Attributes:
        bond: The bond. Its maturity must be a date.
        spread_series: FRED id of the spread over the Treasury yield, such as "BAA10Y".
            The market data has a column with this name.
    """

    bond: Bond
    spread_series: str

    def __post_init__(self) -> None:
        """Check the maturity and the spread series.

        Raises:
            ValueError: If the bond's maturity is a number of years, or `spread_series` is empty.
        """
        if isinstance(self.bond.maturity, NUMBER_TYPES):  # a number would become a 1970 timestamp
            raise ValueError(f"the bond's maturity must be a date, not {self.bond.maturity} years")
        if not isinstance(self.spread_series, str) or not self.spread_series:
            raise ValueError(f"spread_series must be a FRED series id, got {self.spread_series!r}")

    @property
    def maturity(self) -> pd.Timestamp:
        """The maturity date of the bond."""
        return pd.Timestamp(self.bond.maturity)

    @property
    def name(self) -> str:
        """The bond's label, such as "Example Corp 4.5% 2032". Names must be unique in a portfolio."""
        return self.bond.name


class SimPortfolio:
    """The bonds the hedge simulation holds.

    Attributes:
        positions: The positions in the order they were added.
    """

    def __init__(self, positions: Iterable[Position] | None = None) -> None:
        """Create a portfolio, optionally with some positions.

        Args:
            positions: Positions to start with.

        Raises:
            ValueError: If two positions have the same bond name.
        """
        self.positions: list[Position] = []
        for position in positions or []:
            self._append(position)

    def add(self, bond: Bond, spread_series: str) -> Position:
        """Add a bond priced with `spread_series`.

        Args:
            bond: The bond. Its maturity must be a date.
            spread_series: FRED id of the spread series, such as "BAA10Y".

        Returns:
            The new position.

        Raises:
            ValueError: If the maturity is not a date, or the bond name is already in the portfolio.
        """
        return self._append(Position(bond, spread_series))

    def _append(self, position: Position) -> Position:
        """Add a position, after checking that its name is new.

        Per-position columns in the output are named after the bond, so names must be unique.
        """
        if any(held.name == position.name for held in self.positions):
            raise ValueError(f"duplicate bond name {position.name!r}; each position needs its own name")
        self.positions.append(position)
        return position

    def __len__(self) -> int:
        """Return the number of positions."""
        return len(self.positions)

    def __iter__(self) -> Iterator[Position]:
        """Iterate over the positions in the order they were added."""
        return iter(self.positions)

    @property
    def spread_series(self) -> list[str]:
        """The spread series the portfolio needs, each once, in the order first used."""
        return list(dict.fromkeys(position.spread_series for position in self.positions))

    @property
    def maturity(self) -> pd.Timestamp:
        """The latest maturity. The hedge is closed once every bond has matured, so this is that day.

        Raises:
            ValueError: If the portfolio has no positions.
        """
        if not self.positions:
            raise ValueError("the portfolio has no positions, so it has no maturity")
        return max(position.maturity for position in self.positions)


def rating_key(rating: str | None) -> str | None:
    """Return the rating used as a key: the first rating of a split rating, without + or -.

    For example "BBB-" and "BBB-/Ba1" both give "BBB", and "AA+" gives "AA".
    Returns None for a missing rating.
    """
    if rating is None or pd.isna(rating):
        return None
    return str(rating).split("/")[0].strip().replace("+", "").replace("-", "")


def portfolio_from_table(
    table: pd.DataFrame,
    spread_by_rating: Mapping[str, str],
    face: float = 100.0,
    freq: int = 2,
) -> SimPortfolio:
    """Build a portfolio with one position per row of the bond table.

    Each bond's spread series comes from its rating, looked up after dropping + and -
    (BBB- is BBB). A split rating such as "BBB-/Ba1" uses its first part.

    Args:
        table: Rows from bonds.data.load_bonds(), with `Coupon` as a decimal, `Maturity Date`,
            and `Rating`, plus optionally `Issuer` and `CUSIP`.
        spread_by_rating: Maps a rating without + or - (such as "BBB") to a FRED spread series.
            DEFAULT_SPREAD_BY_RATING is one choice.
        face: Face value of each position.
        freq: Coupons per year of each bond.

    Returns:
        A SimPortfolio with one position per row, in table order.

    Raises:
        ValueError: If a bond has no rating or its rating is not in `spread_by_rating`,
            or two bonds have the same name.
    """
    portfolio = SimPortfolio()
    for _, row in table.iterrows():
        bond = bond_from_row(row, face, freq)
        key = rating_key(row.get("Rating"))
        if key is None or key not in spread_by_rating:
            raise ValueError(
                f"no spread series for the rating {row.get('Rating')!r} of {bond.name}; "
                "add it to spread_by_rating"
            )
        portfolio.add(bond, spread_by_rating[key])
    return portfolio
