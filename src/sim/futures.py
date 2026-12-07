"""Treasury futures for the hedge: contract rules, roll dates, the futures DV01 and the contract count.

ZF (5-year) and ZN (10-year) are the two CME contracts the simulation can hedge with.
"""

from dataclasses import dataclass

from datetime import datetime

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay


class CMEHolidayCalendar(AbstractHolidayCalendar):
    """Days CME Treasury futures do not trade, as an approximation of the CME calendar.

    Differs from the US federal calendar in three ways: Good Friday is a holiday (CME is
    closed), Columbus Day and Veterans Day are not (Treasury futures trade on them), and
    Juneteenth is a holiday from 2022. Holidays that fall on a weekend are observed on the
    nearest weekday, except New Year's Day: a Saturday 1 January is observed on no weekday
    (CME trades Friday 31 December, so the Friday stays open), and a Sunday moves to Monday.
    Not an exact CME calendar: early closes and one-off closures are missing.
    """

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date=datetime(2022, 1, 1), observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]
    start_date = pd.Timestamp("2000-01-01")  # the default range (1970-2030) would miss later roll dates
    end_date = pd.Timestamp("2050-12-31")


ZN_ROLL_OFFSET = 6  # the front month expires 7 business days before the last business day of Mar, Jun, Sep, Dec, and the series switches the next day, so the roll is 6 trading days before the last one
ZN_CALENDAR = CustomBusinessDay(calendar=CMEHolidayCalendar())  # business days on the CME Treasury calendar (approximate, see CMEHolidayCalendar)
ROLL_RULES = ("quarter_start", "zn")


@dataclass(frozen=True)
class FuturesContract:
    """A futures contract the hedge can short.

    Attributes:
        ticker: Yahoo ticker of the continuous series, such as "ZF=F".
        treasury_series: FRED Treasury yield its DV01 is regressed on, such as "DGS5".
        point_value: $ per point of price. ZF and ZN are both $1,000.
        roll_rule: When the continuous series switches contracts, see find_roll_dates().
    """

    ticker: str
    treasury_series: str
    point_value: float = 1_000
    roll_rule: str = "quarter_start"

    def __post_init__(self) -> None:
        """Check the roll rule and the point value.

        Raises:
            ValueError: If `roll_rule` is unknown or `point_value` is not positive.
        """
        if self.roll_rule not in ROLL_RULES:
            raise ValueError(f"roll_rule must be one of {ROLL_RULES}, got {self.roll_rule!r}")
        if not self.point_value > 0:  # also catches NaN
            raise ValueError(f"point_value must be a positive number, got {self.point_value!r}")

    def roll_dates(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """Return the roll days of this contract in `index`.

        Args:
            index: The trading days of the data.

        Returns:
            The roll days, from find_roll_dates() with this contract's `roll_rule`.
        """
        return find_roll_dates(index, self.roll_rule)


ZF = FuturesContract("ZF=F", "DGS5", 1_000, "quarter_start")
ZN = FuturesContract("ZN=F", "DGS10", 1_000, "zn")


def _zn_roll_dates(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Return the ZN roll day of each Mar, Jun, Sep and Dec in `index`, counted on a business-day calendar.

    The roll is ZN_ROLL_OFFSET business days before the month's last business day. It is
    then mapped to the first data row on or after that date. Counting on the calendar, not
    on the data rows, means a missing row near month-end does not move the roll.

    Args:
        index: The trading days of the data.

    Returns:
        The roll days, one per quarter-end month the data reaches the roll date in. A month
        is skipped if the data ends before its calendar roll date, if no row falls in the
        month on or after it, or if the roll row is the first row of `index`.
    """
    rolls = []
    quarter_months = sorted({(y, m) for y, m in zip(index.year, index.month) if m % 3 == 0})
    for year, month in quarter_months:
        month_end = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
        last_bday = ZN_CALENDAR.rollback(month_end)  # the last business day on the calendar, not the last data row
        roll_date = last_bday - ZN_ROLL_OFFSET * ZN_CALENDAR
        if index[-1] < roll_date:  # the data stops before the roll, so the roll is not in the data
            continue
        in_month = index[(index >= roll_date) & (index.year == year) & (index.month == month)]
        if len(in_month) == 0 or in_month[0] == index[0]:  # no row to roll on, or nothing held before it
            continue
        rolls.append(in_month[0])
    return rolls


def find_roll_dates(index: pd.DatetimeIndex, rule: str = "quarter_start") -> pd.DatetimeIndex:
    """Return the days a continuous futures series switches to the next contract.

    A continuous series follows the front-month contract, so its price jumps by the
    gap between two contracts when it rolls. The jump is not a gain or loss for a
    hedge that rolls its own position.

    Two rules are supported:
        "quarter_start" (ZF=F): ZF trades until the last business day of its contract
            month (Mar, Jun, Sep, Dec), and the series switches on the next trading
            day, the first one of Jan, Apr, Jul or Oct. Evidence (DGS5 vs ZF=F,
            2020-2025): on those days the futures change minus the change implied by
            the yield move (DV01 about $44) was the largest of the surrounding 17
            trading days in 13 of 20 quarters (top 3 in 17), e.g. 2021-04-01 -$643,
            2022-01-03 -$633, 2022-10-03 -$806. The last day of the quarter-end month
            was ordinary. Weak quarters (2023-04, 2024-01) had small contract gaps.
        "zn" (ZN=F): the front month expires 7 business days before the last business
            day of Mar, Jun, Sep and Dec, and the series switches on the next trading
            day. The roll day is ZN_ROLL_OFFSET business days before the month's last
            business day, counted on CMEHolidayCalendar (an approximation of the CME
            calendar: Good Friday is a holiday, Columbus and Veterans Day are not). The
            roll is the first data row on or after that date, so a missing row does not
            move it.

    Args:
        index: The trading days of the data.
        rule: "quarter_start" or "zn".

    Returns:
        The roll days. For "quarter_start": the first trading day of each Jan, Apr, Jul
        and Oct in `index`. The first day of `index` is skipped, since there is no
        previous close to jump from. For "zn": one per quarter-end month whose calendar
        roll date the data reaches (see the rule above).

    Raises:
        ValueError: If `rule` is unknown.
    """
    if rule == "quarter_start":
        rolls = [days.iloc[0] for (_, month), days in index.to_series().groupby([index.year, index.month])
                 if month % 3 == 1 and days.iloc[0] != index[0]]
    elif rule == "zn":
        rolls = _zn_roll_dates(index)
    else:
        raise ValueError(f"unknown roll rule {rule!r}, use 'quarter_start' or 'zn'")
    return pd.DatetimeIndex(rolls)


def futures_dv01(df: pd.DataFrame, contract: FuturesContract = ZF, window: int = 60) -> pd.Series:
    """Estimate the $ loss per futures contract when the Treasury yield rises 1bp.

    Roll days are left out of the regression: on those days the futures change is
    the gap between two contracts, not a response to the yield move.

    Args:
        df: Market data from load_market_data().
        contract: The futures contract. Its `point_value` and roll days are used.
        window: Rolling window in days for the regression.

    Returns:
        A Series indexed by date. The first estimate is on row `window`, the
        first day with `window` daily changes, so earlier days are NaN (no
        look-ahead). A roll day counts as a day in the window but its change
        is left out, so a window with a roll needs one value fewer. A window
        where the yield did not move, or where the estimate is not positive,
        is NaN. There is no forward fill: the hedge simulation does not
        rebalance on those days.

    Raises:
        ValueError: If no window gives a usable estimate, for example when
            `df` has fewer than `window` days.
    """
    rolls = df.index.isin(contract.roll_dates(df.index))
    d_price = (df["fut"].diff() * contract.point_value).mask(rolls)
    d_bp = (df["tsy"].diff() * 10_000).mask(rolls)  # same days in both, so cov and var use one sample
    count = d_bp.rolling(window).count()  # changes in the window; the first day has none
    rolls_in_window = pd.Series(rolls, index=df.index).astype(int).rolling(window).sum()
    enough = count + rolls_in_window >= window  # a masked roll day counts as a full day
    var = d_bp.rolling(window, min_periods=1).var()
    beta = d_price.rolling(window, min_periods=1).cov(d_bp) / var.where(var > 0)  # flat yields: no estimate
    estimate = (-beta).where(enough)
    dv01 = estimate.where(estimate > 0)  # a futures price that rises with yields is noise, not a hedge ratio
    if dv01.isna().all():
        raise ValueError(f"no {window}-day window with moving yields to estimate the futures DV01 "
                         f"({len(df)} days of data)")
    return dv01


def contracts_to_short(bond_dv01: float, fut_dv01: float) -> int:
    """Return the number of futures contracts to short (a positive whole number).

    Args:
        bond_dv01: The bond's DV01 in $.
        fut_dv01: One contract's DV01 in $.

    Raises:
        ValueError: If `fut_dv01` is not a positive number.
    """
    if not fut_dv01 > 0 or fut_dv01 == float("inf"):  # also catches NaN
        raise ValueError(f"futures DV01 must be a positive number, got {fut_dv01!r}")
    return int(round(bond_dv01 / fut_dv01))
