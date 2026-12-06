"""Credit spreads and the default probability they imply."""

import math


def implied_default_probability(spread: float, recovery: float = 0.4, years: float = 5.0) -> float:
    """Return the default probability over `years` implied by a credit spread.

    Uses the flat-hazard formula 1 - exp(-spread / (1 - recovery) * years). The spread
    is the loss rate per year, so dividing by (1 - recovery) turns it into a hazard rate.

    Args:
        spread: Credit spread as a decimal (0.01 means 100 bp).
        recovery: Share of the bond recovered on default, as a decimal. Must be in [0, 1).
        years: Horizon in years.

    Returns:
        The probability of default by the horizon, as a decimal.

    Raises:
        ValueError: If `recovery` is not in [0, 1), or `spread` or `years` is negative.
    """
    if not 0 <= recovery < 1:
        raise ValueError(f"recovery must be in [0, 1), got {recovery!r}")
    if not spread >= 0:  # written this way so NaN is rejected too
        raise ValueError(f"spread must be 0 or more, got {spread!r}")
    if not years >= 0:
        raise ValueError(f"years must be 0 or more, got {years!r}")
    hazard = spread / (1 - recovery)  # annual default rate implied by the loss rate
    return 1 - math.exp(-hazard * years)
