"""FRED data client: fetch series, align them and clean the gaps. See `fred.fred_api`."""

from .fred_api import (
    FredError,
    clean_dataset,
    get_dataset,
    get_latest,
    get_series,
    get_series_info,
    search_series,
)

__all__ = [
    "get_series",
    "get_latest",
    "get_dataset",
    "clean_dataset",
    "get_series_info",
    "search_series",
    "FredError",
]
