"""Treasury curve from FRED and bond spreads over it.

FRED's DGS yields are semiannual bond-equivalent yields (quoted per two periods a
year). spread() subtracts them from a bond's yield as given, so for a bond with
freq != 2 the two sides use different compounding. Convert one side first if the
spread must be exact for a quarterly or monthly bond.
"""

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from fred.fred_api import get_latest


TENORS = {5: "DGS5", 7: "DGS7", 10: "DGS10"}


def interp_yield(yields: Sequence[float], tenors: Sequence[float], years: float) -> float:
    """Read a yield off a curve at a maturity, by linear interpolation.

    Between two points the yield is a straight line. Beyond the shortest or longest
    tenor the yield is held flat at that end (numpy.interp does this), so a value
    at or below the first tenor gives the first yield.

    Args:
        yields: Yields as decimals, one per curve point.
        tenors: Tenors in years of the same points, strictly ascending.
        years: Maturity in years.

    Returns:
        The interpolated yield as a decimal.

    Raises:
        ValueError: If `yields` and `tenors` differ in length, or `tenors` is not strictly ascending.
    """
    if len(yields) != len(tenors):
        raise ValueError(f"yields and tenors need the same length, got {len(yields)} and {len(tenors)}")
    if any(later <= earlier for earlier, later in zip(tenors, tenors[1:])):
        raise ValueError(f"tenors must be strictly ascending, got {list(tenors)!r}")
    return float(np.interp(years, tenors, yields))


def treasury_curve() -> pd.Series:
    """Return the latest 5/7/10-year Treasury yields from FRED.

    Fetches the last 10 prints of each series in TENORS and keeps the latest
    date on which all three exist. Every call hits FRED (3 requests); nothing is
    cached.

    Returns:
        A Series of decimal yields indexed by tenor in years (5, 7, 10), sorted by
        tenor. The date is stored in `.attrs["as_of"]`.

    Raises:
        RuntimeError: If none of the 10 dates has all three yields.
    """
    data = pd.concat({t: get_latest(sid, n=10) for t, sid in TENORS.items()}, axis=1).dropna()
    if data.empty:
        raise RuntimeError("No date in the last 10 FRED prints has all of DGS5, DGS7, DGS10.")
    latest = (data.iloc[-1] / 100).sort_index()  # FRED quotes percent; sorted by tenor
    latest.attrs["as_of"] = data.index[-1].date()
    return latest


def treasury_yield(years: float, curve: pd.Series | None = None) -> float:
    """Return the Treasury yield at `years`, linearly interpolated.

    Uses the 5/7/10-year yields from treasury_curve(), all from the same date.
    Outside 5-10 years it holds the end value flat and issues a `UserWarning`.
    Each call makes 3 FRED requests unless `curve` is given.

    Args:
        years: Maturity in years.
        curve: A curve from treasury_curve(), to reuse across many calls. Fetched
            from FRED when omitted. Sorted by tenor here, so its order does not matter.

    Returns:
        The interpolated yield as a decimal (semiannual bond-equivalent, like DGS).
    """
    if curve is None:
        curve = treasury_curve()
    curve = curve.sort_index()  # interpolation needs ascending tenors
    lo, hi = curve.index.min(), curve.index.max()
    if not lo <= years <= hi:
        warnings.warn(f"{years:.2f}y is outside {lo}-{hi}y; using flat extrapolation.", UserWarning, stacklevel=2)
    return interp_yield(curve.values, curve.index.to_list(), years)


def spread(bond_yield: float, years: float, curve: pd.Series | None = None) -> float:
    """Return the bond's yield minus the Treasury yield at the same maturity.

    The Treasury side is semiannual bond-equivalent (see the module docstring), so a
    bond with freq != 2 should have its yield converted to semiannual first.

    Args:
        bond_yield: The bond's yield as a decimal.
        years: The bond's years to maturity.
        curve: A curve from treasury_curve(), to reuse across many bonds. Fetched
            from FRED when omitted.

    Returns:
        The spread as a decimal; multiply by 10,000 for basis points.
    """
    return bond_yield - treasury_yield(years, curve)
