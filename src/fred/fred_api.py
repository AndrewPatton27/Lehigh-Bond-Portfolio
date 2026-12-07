"""
FRED API helper for the Lehigh Bond Portfolio project

Setup:
    Get a free API key: https://fredaccount.stlouisfed.org/apikeys
    Put it in the repo root .env as:  FRED_API_KEY=your_key_here

Usage:
    from fred.fred_api import get_series, get_dataset, report_missing, clean_dataset

    ten_year = get_series("DGS10", start="2020-01-01")
    rates = get_dataset({"UST_5Y": "DGS5", "UST_10Y": "DGS10", "SOFR": "SOFR"})
    report_missing(rates)
    rates = clean_dataset(rates)  # common date range, no NaNs (see clean_dataset)
"""

import os
import time

import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv

BASE_URL = "https://api.stlouisfed.org/fred"
TIMEOUT_SECONDS = 30
RETRY_DELAYS = (1, 2, 4)  # seconds to wait before each retry: up to 3 retries, 4 attempts in all
RETRY_STATUSES = (429, 500, 502, 503, 504)  # rate limit and server errors; other errors are not retried
_ENV_LOADED = False  # the .env file is read once, on the first call to get_api_key()


class FredError(RuntimeError):
    """Raised when FRED cannot be reached or returns an error or unusable data."""


def _load_env_once() -> None:
    """Load the .env file found from the current directory upward, once.

    Done lazily, not at import, so importing this module never reads a file or
    changes os.environ. load_dotenv does not overwrite a variable that is already set.
    """
    global _ENV_LOADED
    if not _ENV_LOADED:
        path = find_dotenv(usecwd=True)
        if path:
            load_dotenv(path)
        _ENV_LOADED = True


def _sleep(seconds: float) -> None:
    """Wait between retries. A separate function so tests can replace it."""
    time.sleep(seconds)


def _redact(text: str, key: str) -> str:
    """Return `text` with the API key replaced by ***, so error messages never show it."""
    return text.replace(key, "***") if key else text


def _field(data: dict, name: str, what: str):
    """Return `data[name]`, or raise FredError if FRED's reply does not have it.

    Args:
        data: The parsed JSON reply.
        name: The key the reply must contain, such as "observations".
        what: What was requested (a series ID or search text), for the message.

    Raises:
        FredError: If `data` is not a dict or has no `name` key.
    """
    if not isinstance(data, dict) or name not in data:
        raise FredError(f"FRED reply has no '{name}' ({what}); the reply format may have changed.")
    return data[name]


def get_api_key() -> str:
    """Return the FRED API key from the environment (loaded from .env once).

    Raises:
        FredError: If FRED_API_KEY is not set or is blank.
    """
    _load_env_once()
    key = os.environ.get("FRED_API_KEY", "").strip()  # "" default: unset key hits the FredError below
    if not key:
        raise FredError(
            "FRED_API_KEY is not set. Add it to the repo root .env "
            "(see .env.example); never hard code or commit your real key"
        )
    return key


def fred_get(endpoint: str, **params) -> dict:
    """Call a FRED endpoint and return the parsed JSON.

    A 429 (rate limit) or 5xx reply is retried up to 3 times with waits of 1, 2 and
    4 seconds. Any other non-200 reply raises FredError with the status and the
    reply text, with the API key redacted.

    Raises:
        FredError: If FRED cannot be reached, keeps failing after the retries, returns
            an error, or returns something that is not a JSON object.
    """
    key = get_api_key()
    params = {**params, "api_key": key, "file_type": "json"}
    url = f"{BASE_URL}/{endpoint}"
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            resp = requests.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            # `from None`: requests error messages embed the URL, which contains the key
            raise FredError(f"Could not reach FRED ({type(exc).__name__}).") from None
        if resp.status_code not in RETRY_STATUSES:
            break
        if attempt < len(RETRY_DELAYS):
            _sleep(RETRY_DELAYS[attempt])
    else:  # every attempt got a retryable status
        raise FredError(
            f"FRED returned HTTP {resp.status_code} after {len(RETRY_DELAYS) + 1} attempts: "
            f"{_redact(resp.text[:300], key)!r}"
        )

    if resp.status_code != 200:
        # FRED sends its error as JSON; show that message when there is one
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and "error_message" in body:
            raise FredError(_redact(f"FRED error {body.get('error_code')}: {body['error_message']}", key))
        raise FredError(f"FRED returned HTTP {resp.status_code}: {_redact(resp.text[:300], key)!r}")

    try:
        data = resp.json()
    except ValueError:
        # Show what actually came back (never print the API key)
        raise FredError(
            f"FRED returned invalid response.\n  status: {resp.status_code}\n"
            f"  content-type: {resp.headers.get('Content-Type')}\n"
            f"  body (first 300 chars): {_redact(resp.text[:300], key)!r}\n"
            f"  possible invalid key - FRED KEY len: {len(key)} (FRED keys are 32 chars)"
        ) from None

    if not isinstance(data, dict):
        raise FredError(f"FRED returned JSON that is not an object: {type(data).__name__}")
    if "error_message" in data:
        raise FredError(_redact(f"FRED error {data.get('error_code')}: {data['error_message']}", key))
    return data


def _to_series(observations: list[dict], series_id: str) -> pd.Series:
    """Turn FRED observations into a date-indexed float Series."""
    if not observations:
        raise FredError(f"FRED returned no observations for {series_id}.")
    df = pd.DataFrame(observations)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # "." = missing
    return df.set_index("date")["value"].rename(series_id)


def get_series(series_id: str, start: str | None = None, end: str | None = None) -> pd.Series:
    """Fetch a series as a date-indexed float Series (oldest first).

    start/end are YYYY-MM-DD strings; omit for FRED's defaults (full history).

    Raises:
        FredError: If the request fails, the reply has no `observations`, or it is empty.
    """
    params = {"series_id": series_id}
    if start:
        params["observation_start"] = start
    if end:
        params["observation_end"] = end
    obs = _field(fred_get("series/observations", **params), "observations", series_id)
    return _to_series(obs, series_id)


def get_latest(series_id: str, n: int = 10) -> pd.Series:
    """Fetch the most recent n observations of a series (oldest first).

    Raises:
        FredError: If the request fails or the reply has no `observations`.
    """
    data = fred_get("series/observations", series_id=series_id, sort_order="desc", limit=n)
    return _to_series(_field(data, "observations", series_id), series_id).sort_index()


def get_dataset(
    series: dict[str, str],
    start: str | None = None,
    end: str | None = None,
    ffill: bool = False,
) -> pd.DataFrame:
    """Fetch several series and align them on date.

    series maps column name -> FRED series ID, e.g. {"UST_10Y": "DGS10"}.
    Uses an outer join so no observation is silently dropped, then removes dates
    where every series is missing. Remaining gaps stay NaN unless ffill=True.
    """
    data = pd.concat(
        {name: get_series(sid, start, end) for name, sid in series.items()}, axis=1
    ).sort_index()
    data.index.name = "date"
    data = data.dropna(how="all")
    return data.ffill() if ffill else data


def report_missing(data: pd.DataFrame, max_listed: int = 15) -> None:
    """Print the date range and any missing observations per series."""
    if data.empty:  # min()/max() of an empty index is NaT, which can't be formatted
        print("0 rows")
        return
    print(f"{len(data)} rows, {data.index.min():%Y-%m-%d} to {data.index.max():%Y-%m-%d}")
    for col in data.columns:
        missing = data.index[data[col].isna()]
        print(f"  {col}: {len(missing)} missing observation(s)")
        if 0 < len(missing) <= max_listed:
            print("    dates:", ", ".join(f"{d:%Y-%m-%d}" for d in missing))

def fill_gaps(data: pd.DataFrame, limit: int | None = 3) -> pd.DataFrame:
    """Forward-fill short gaps (holidays, one-off missing prints).

    limit caps how many consecutive missing days get filled, so a long outage
    stays NaN instead of being covered by a stale value. None = no cap, 0 = no fill.
    """
    if limit == 0:  # pandas rejects limit=0
        return data
    return data.ffill(limit=limit)


def drop_missing(data: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Drop dates where any of the given columns (default: all) is missing."""
    return data.dropna(how="any", subset=columns)


def clean_dataset(data: pd.DataFrame, fill_limit: int | None = 0) -> pd.DataFrame:
    """Forward-fill gaps of up to `fill_limit` rows, then drop dates that are still missing.

    The default fill_limit=0 fills nothing: missing dates are dropped. Pass a number
    (e.g. 3) to fill short gaps first.
    """
    return drop_missing(fill_gaps(data, fill_limit))


def get_series_info(series_id: str) -> dict:
    """Return a series' metadata (title, units, frequency, date range, last update).

    Raises:
        FredError: If the request fails, the reply has no `seriess`, or it is empty.
    """
    info = _field(fred_get("series", series_id=series_id), "seriess", series_id)
    if not info:
        raise FredError(f"FRED has no series with ID {series_id}.")
    return info[0]


def search_series(text: str, limit: int = 5) -> pd.DataFrame:
    """Search for series by keyword.

    Raises:
        FredError: If the request fails or the reply has no `seriess`.
    """
    res = _field(fred_get("series/search", search_text=text, limit=limit), "seriess", text)
    columns = ["id", "title", "frequency_short", "units_short"]
    return pd.DataFrame(res, columns=columns)


if __name__ == "__main__":
    info = get_series_info("DGS10")
    print(f"{info['id']}: {info['title']} ({info['units_short']}, {info['frequency_short']})")
    print(get_latest("DGS10", n=5))
