"""Treasury curve (FRED DGS5/DGS7/DGS10) and bond spreads over it. See `rates.treasury_curve`."""

from .treasury_curve import interp_yield, spread, treasury_curve, treasury_yield

__all__ = ["treasury_curve", "treasury_yield", "spread", "interp_yield"]
