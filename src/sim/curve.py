"""Treasury yield curve for pricing: the FRED curve tenors, and a yield read off the curve at any maturity.

A bond is priced at the Treasury yield at its remaining maturity plus its credit spread.
The credit spread is taken to be the same at every maturity (a flat credit term structure).
"""

from collections.abc import Sequence

import numpy as np

CURVE_TENORS: dict[str, float] = {  # FRED id -> tenor in years
    "DGS1MO": 1 / 12,
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1,
    "DGS2": 2,
    "DGS3": 3,
    "DGS5": 5,
    "DGS7": 7,
    "DGS10": 10,
    "DGS20": 20,
    "DGS30": 30,
}
DEFAULT_CURVE: tuple[str, ...] = ("DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30")


def curve_columns(curve_series: Sequence[str]) -> tuple[str, ...]:
    """Return the market column names for the curve series.

    Args:
        curve_series: FRED ids of the curve points, e.g. DEFAULT_CURVE.

    Returns:
        One column name per id, "curve_<id>" (e.g. "curve_DGS5"), in the same order.
    """
    return tuple(f"curve_{sid}" for sid in curve_series)


def check_curve(curve_series: Sequence[str]) -> tuple[str, ...]:
    """Check the curve series and return them sorted by tenor, without duplicates.

    Args:
        curve_series: FRED ids of the curve points, in any order.

    Returns:
        The unique ids sorted by tenor (shortest first).

    Raises:
        ValueError: If a single string is given instead of a sequence, fewer than two
            distinct ids are given, or an id is not in CURVE_TENORS.
    """
    if isinstance(curve_series, str):
        raise ValueError(f"curve_series needs a sequence of FRED ids, not the string {curve_series!r}")
    ids = list(dict.fromkeys(curve_series))  # a repeated id is one point, so keep the first
    if len(ids) < 2:
        raise ValueError(f"curve_series needs at least two FRED ids, got {list(curve_series)!r}")
    unknown = [sid for sid in ids if sid not in CURVE_TENORS]
    if unknown:
        raise ValueError(f"unknown curve series {unknown}; known ids are {list(CURVE_TENORS)}")
    return tuple(sorted(ids, key=CURVE_TENORS.__getitem__))


def curve_yield(yields: Sequence[float], tenors: Sequence[float], years: float) -> float:
    """Read the Treasury yield off the curve at a maturity, by linear interpolation.

    Between two points the yield is a straight line. Beyond the shortest or longest
    tenor the yield is held flat at that end (numpy.interp does this).

    Args:
        yields: Yields in decimals, one per curve point.
        tenors: Tenors in years of the same points, ascending.
        years: Remaining maturity in years. A value at or below 0 gives the shortest yield.

    Returns:
        The interpolated yield in decimals.

    Raises:
        ValueError: If `yields` and `tenors` differ in length, or `tenors` is not strictly ascending.
    """
    if len(yields) != len(tenors):
        raise ValueError(f"yields and tenors need the same length, got {len(yields)} and {len(tenors)}")
    if any(later <= earlier for earlier, later in zip(tenors, tenors[1:])):
        raise ValueError(f"tenors must be strictly ascending, got {list(tenors)!r}")
    return float(np.interp(max(years, 0.0), tenors, yields))
