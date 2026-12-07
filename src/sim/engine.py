"""The hedge engine: runs a bond portfolio day by day, with and without a Treasury futures hedge.

The hedge is a short in the futures contract, sized so its DV01 offsets the DV01 of the whole portfolio.
"""

import math
import numbers
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bonds.tenor import years_between

from .curve import CURVE_TENORS, check_curve, curve_columns, curve_yield
from .futures import ZF, FuturesContract, contracts_to_short, futures_dv01
from .portfolio import Position, SimPortfolio

REQUIRED_COLUMNS = ("tsy", "fut", "rf")  # the market columns the hedge needs, besides one spread column per position


def _is_real(value: object) -> bool:
    """Return True for a real number that is not a bool (a bool is an int in Python).

    Args:
        value: The value to check.

    Returns:
        True if `value` is a numbers.Real and not a bool.
    """
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


@dataclass(frozen=True)
class HedgeConfig:
    """Settings of the hedge.

    Attributes:
        futures: The futures contract the portfolio is hedged with. ZF is the 5-year, ZN the 10-year.
        rebalance_every: Trading days between rebalances. 21 is about one month.
        cost_per_contract: $ charged per contract traded, on each trade.
        dv01_window: Rolling window in days for the futures DV01 estimate.
        curve_series: FRED ids of the Treasury curve that prices each bond at its remaining
            maturity (see sim.curve). None prices every bond at the futures' Treasury series
            `tsy`, the old flat pricing, kept so old results and the legacy equivalence tests still hold.
        charge_rolls: If True, each quarterly roll closes and reopens the short, so a roll day
            with a short held into it is charged 2 * |short| * cost_per_contract (one charge per
            side), or, if it is also a rebalance day, the trades are charged as one close and
            one open (see HedgeSimulation.run()). False charges no roll cost, as
            scripts/sims/1msimulation.py does.
        leverage: Gross leverage of the fund, at least 1. None is unlevered. With leverage,
            NAV is the bond value on the first reported day divided by `leverage`, and the rest
            is a fixed loan that costs `financing_series + financing_spread` a year (see run()).
        financing_series: Market column with the annual financing rate as a decimal, read on the
            previous day (no look-ahead). The default "rf" is the 3-month Treasury rate.
        financing_spread: Decimal added to the financing rate, e.g. 0.005 for 50 bp.
        yield_beta: If True and `curve_series` is set, each position's yield at its remaining
            maturity is regressed on `tsy`: the beta is the rolling OLS slope of its daily change
            on the daily change of `tsy`, over `dv01_window` days, using data up to and including
            the day (no backfill; 1.0 while there is no estimate). The hedge is then sized on
            sum(bond_dv01 * beta) instead of sum(bond_dv01). False (the default) and no curve
            both use beta 1. The `hedge_dv01` column always holds the DV01 the hedge is sized on.

    Assumption: the bond yield is assumed to move 1:1 with the futures' Treasury series
    (`tsy`), so the hedge DV01 is the bonds' DV01 unchanged. `yield_beta` replaces this
    with the rolling regression above; the default of False keeps the 1:1 assumption.
    """

    futures: FuturesContract = ZF
    rebalance_every: int = 21
    cost_per_contract: float = 2.50
    dv01_window: int = 60
    curve_series: tuple[str, ...] | None = None
    charge_rolls: bool = True
    leverage: float | None = None
    financing_series: str = "rf"
    financing_spread: float = 0.0
    yield_beta: bool = False

    def __post_init__(self) -> None:
        """Check the settings and sort the curve series by tenor.

        Raises:
            ValueError: If `futures` is not a FuturesContract, `rebalance_every` or `dv01_window`
                is not a whole number (a bool is rejected too), `rebalance_every` is below 1,
                `dv01_window` is below 2 (a regression needs two points), `cost_per_contract`
                is not a finite number of 0 or more, `leverage` is set but not a finite number
                of 1 or more, `financing_spread` is not finite, `financing_series` is not a
                column name, `yield_beta` is not a bool, or `curve_series` is not a valid
                curve (see check_curve()).
        """
        if not isinstance(self.futures, FuturesContract):
            raise ValueError(f"futures must be a FuturesContract such as ZF or ZN, got {self.futures!r}")
        # type first: math.isfinite on a string would raise TypeError, and a bool is an int in Python
        if self.leverage is not None and (not _is_real(self.leverage) or not math.isfinite(self.leverage)
                                          or self.leverage < 1):
            raise ValueError(f"leverage must be a finite number of 1 or more, or None, got {self.leverage!r}")
        if not _is_real(self.financing_spread) or not math.isfinite(self.financing_spread):
            raise ValueError(f"financing_spread must be a finite decimal, got {self.financing_spread!r}")
        if not isinstance(self.financing_series, str) or not self.financing_series:
            raise ValueError(f"financing_series must be a market column name, got {self.financing_series!r}")
        if not isinstance(self.yield_beta, bool):
            raise ValueError(f"yield_beta must be True or False, got {self.yield_beta!r}")
        for name in ("rebalance_every", "dv01_window"):  # bool is an int in Python, so exclude it by hand
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool):
                raise ValueError(f"{name} must be a whole number, got {value!r}")
        if self.rebalance_every < 1:
            raise ValueError(f"rebalance_every must be at least 1 trading day, got {self.rebalance_every!r}")
        if not math.isfinite(self.cost_per_contract) or self.cost_per_contract < 0:  # also catches NaN
            raise ValueError(f"cost_per_contract must be a finite number of 0 or more, got {self.cost_per_contract!r}")
        if self.dv01_window < 2:
            raise ValueError(f"dv01_window must be at least 2 days, got {self.dv01_window!r}")
        if self.curve_series is not None:  # frozen dataclass, so set the normalised tuple directly
            object.__setattr__(self, "curve_series", check_curve(self.curve_series))


def _position_day(
    position: Position, date: pd.Timestamp, treasury: float, spread: float, prev: dict | None
) -> tuple[dict, dict]:
    """Value one position on one day and split its change from the previous day.

    Args:
        position: The position.
        date: The day.
        treasury: The Treasury yield the position is priced at on the day: the futures'
            series with no curve, or the curve read at the bond's remaining maturity.
        spread: The position's spread on the day.
        prev: The position's state on the previous day (from this function), or None on the first day.

    Returns:
        A tuple of the day's pieces (value, bond_dv01, yield_, treasury, bond_pnl, time_pnl,
        rate_pnl, spread_pnl, carry) and the state to pass on to the next day.
    """
    bond = position.bond
    maturity = position.maturity
    y = treasury + spread  # yield = Treasury + spread
    matured = date >= maturity  # the final payment is booked as carry, so the bond is worth 0 from then on
    value = 0.0 if matured else bond.value(y, date)  # $ value of the position
    b_dv01 = 0.0 if matured else bond.dv01(y, date)  # $ per 1bp

    pieces = dict(value=value, bond_dv01=b_dv01, yield_=y, treasury=treasury, bond_pnl=0.0, time_pnl=0.0,
                  rate_pnl=0.0, spread_pnl=0.0, carry=0.0)
    if prev is not None:
        value_old_yield = 0.0 if matured else bond.value(prev["yield"], date)
        value_new_rate = 0.0 if matured else bond.value(treasury + prev["spread"], date)
        pieces["time_pnl"] = value_old_yield - prev["value"]
        pieces["rate_pnl"] = value_new_rate - value_old_yield
        pieces["spread_pnl"] = value - value_new_rate
        pieces["bond_pnl"] = value - prev["value"]
        # coupons paid since the previous day; value() is the dirty price, which drops by the coupon
        # on the payment date, so booking the cash that day (not a daily accrual) offsets the drop
        if prev["date"] < maturity:  # nothing is left to pay once the bond has matured
            prev_flows = bond.cash_flows(prev["date"])
            pieces["carry"] = float(prev_flows.loc[prev_flows["t"] <= years_between(prev["date"], date) + 1e-9,
                                                   "cash_flow"].sum())

    state = {"date": date, "value": value, "yield": y, "spread": spread}
    return pieces, state


def _check_no_nan(market: pd.DataFrame, checks: list[tuple[str, int]]) -> None:
    """Raise if a market column has a NaN on or after its row.

    A NaN would silently turn into a NaN P&L or a skipped rebalance, so it is an error
    instead. The first NaN date is named so the gap can be found in the data.

    Args:
        market: Market data from load_market_data().
        checks: Pairs of (column, first row number to check). Rows before that row are not checked.

    Raises:
        ValueError: If a checked column has a NaN; the message names the column and the first such date.
    """
    for col, from_row in checks:
        bad = market[col].iloc[from_row:].isna()
        if bad.any():
            first_bad = bad[bad].index[0]
            raise ValueError(f"market column {col!r} is NaN on {pd.Timestamp(first_bad):%Y-%m-%d}; "
                             f"fill or drop the gap before the simulation")


def _treasury_path(market: pd.DataFrame, position: Position, curve_cols: tuple[str, ...], tenors: list[float]) -> np.ndarray:
    """Return the Treasury yield at the position's remaining maturity on every row of the market data.

    This is the same curve read as the pricing in run(), applied to all rows, so the
    beta regression can use the days before `start` too.

    Args:
        market: Market data with the curve columns.
        position: The position; its maturity sets the remaining life on each day.
        curve_cols: The curve's market columns, in tenor order.
        tenors: The curve's tenors in years, in the same order.

    Returns:
        One yield in decimals per row of `market`.
    """
    values = market[list(curve_cols)].to_numpy()
    return np.array([curve_yield(row, tenors, years_between(date, position.maturity))
                     for date, row in zip(market.index, values)])


def _yield_beta(path: np.ndarray, tsy: pd.Series, window: int) -> np.ndarray:
    """Return each day's rolling OLS beta of a yield path's daily change on the Treasury daily change.

    The regression uses the changes up to and including the day, as futures_dv01() does,
    so the first estimate is on row `window` and nothing is filled backwards. A window
    with no usable slope (the Treasury yield did not move) gives 1.0, the same as no beta.

    Args:
        path: The position's yield at its remaining maturity, one value per row.
        tsy: The futures' Treasury yield, one value per row.
        window: Rolling window in days.

    Returns:
        One beta per row, with no NaN.
    """
    d_path = pd.Series(path, index=tsy.index).diff()
    d_tsy = tsy.diff()
    var = d_tsy.rolling(window).var()
    beta = d_path.rolling(window).cov(d_tsy) / var.where(var > 0)  # flat Treasury yields: no slope
    return beta.fillna(1.0).to_numpy()  # no estimate yet: treat the bond as moving 1:1, as without a beta


class HedgeSimulation:
    """Runs a portfolio day by day, hedged with futures and unhedged.

    Attributes:
        portfolio: The bonds held.
        market: Market data from load_market_data(), with columns tsy, rf, fut and one
            column per spread series the portfolio uses.
        config: The hedge settings.
    """

    def __init__(self, portfolio: SimPortfolio, market: pd.DataFrame, config: HedgeConfig | None = None) -> None:
        """Check the inputs and store them.

        Args:
            portfolio: The bonds to hold.
            market: Market data from load_market_data().
            config: The hedge settings. Defaults to HedgeConfig().

        Raises:
            ValueError: If the portfolio is empty, the market data lacks a column the
                simulation needs (tsy, fut, rf or a spread series of the portfolio), or the
                market data was loaded for another contract than `config.futures` (for example
                ZF data with a ZN config, which would apply ZN roll days to ZF prices). The
                check runs only when load_market_data() recorded the contract in `market.attrs`.
                With `config.curve_series` set, the market must also have every curve column,
                and if load_market_data() recorded a different curve in `market.attrs`, that is
                an error too. With no curve in the config the attrs curve is not checked.
                The index must be a DatetimeIndex with unique dates in increasing order.
        """
        if len(portfolio) == 0:
            raise ValueError("the portfolio has no positions to simulate")
        missing = [c for c in (*REQUIRED_COLUMNS, *portfolio.spread_series) if c not in market.columns]
        if missing:
            raise ValueError(f"market data has no column {missing}; load it with load_market_data() "
                             f"for the portfolio's spread series {portfolio.spread_series}")
        # the day-by-day logic walks the rows in order and looks back one row, so the dates must be unique and sorted
        if not isinstance(market.index, pd.DatetimeIndex):
            raise ValueError(f"market data must be indexed by date, got a {type(market.index).__name__} index")
        if not market.index.is_unique:
            raise ValueError("market data has duplicate dates; each trading day must appear once")
        if not market.index.is_monotonic_increasing:
            raise ValueError("market data dates must be in increasing order")
        self.config = HedgeConfig() if config is None else config
        # attrs are set by load_market_data(); synthetic data has none, so the check is skipped
        loaded = {"treasury_series": self.config.futures.treasury_series, "futures_ticker": self.config.futures.ticker}
        for key, wanted in loaded.items():
            if key in market.attrs and market.attrs[key] != wanted:
                raise ValueError(f"market data was loaded for {key} {market.attrs[key]!r}, but the config "
                                 f"needs {wanted!r}; reload it with load_market_data() for this contract")
        if self.config.curve_series is not None:
            needed = curve_columns(self.config.curve_series)
            missing_curve = [c for c in needed if c not in market.columns]
            if missing_curve:
                raise ValueError(f"market data has no curve column {missing_curve}; load it with "
                                 f"load_market_data(..., curve_series={list(self.config.curve_series)})")
            loaded_curve = market.attrs.get("curve_series")
            if loaded_curve is not None and list(loaded_curve) != list(self.config.curve_series):
                raise ValueError(f"market data was loaded with curve_series {list(loaded_curve)}, but the config "
                                 f"needs {list(self.config.curve_series)}; reload it with load_market_data() "
                                 f"for this curve")
        if self.config.leverage is not None and self.config.financing_series not in market.columns:
            raise ValueError(f"market data has no financing column {self.config.financing_series!r}; "
                             f"set HedgeConfig.financing_series to a column of the market data")
        self.portfolio = portfolio
        self.market = market

    def run(self, start: str | pd.Timestamp | None = None) -> pd.DataFrame:
        """Run the hedged and unhedged simulation day by day.

        Each position's day change in value is split in three. `time_pnl` is the
        change from one day passing at the old yield. `rate_pnl` is the change from
        the Treasury yield moving, and `spread_pnl` is the change from the spread
        moving. With a curve (`HedgeConfig.curve_series`), each bond's Treasury yield
        is read off the curve at its remaining maturity, so `rate_pnl` also includes
        roll-down: the bond sliding down the curve as it ages. `carry` is the coupon
        cash paid that day (0 on most days); the value is a dirty price, so its
        accrued interest is already in `time_pnl`. On roll days the futures price
        change is replaced by the change the yield move implies, because the raw
        change is the gap between two contracts. If that day has no DV01 estimate,
        the last one before it is used. No short is held until the first day with a
        futures DV01 estimate; the first rebalance is that day, then one every
        `rebalance_every` days. The short is sized on the sum of the positions' hedge
        DV01s (`hedge_dv01`): their DV01s, each times its beta when `yield_beta` is on.
        A rebalance day with no estimate waits for the next day that has one. The
        short is closed once every position has matured, and its cost is charged that
        day. On a roll day with a short held into it, the short is closed and reopened,
        so `charge_rolls` changes the cost of that day. With no rebalance that day the
        cost is 2 * |short| * cost_per_contract. If the roll is also a rebalance day, the
        trades are close |short| and open |new_short|, so the cost is
        (|short| + |new_short|) * cost_per_contract, not the roll charge plus the
        rebalance trade. A roll day that is also the close-out day gets no roll charge:
        its cost is only the close-out, |short| * cost_per_contract.

        With `HedgeConfig.leverage` set, the fund's NAV is the bond value on the first
        reported day divided by the leverage, and the rest of that value is a loan that
        stays fixed. Each day after the first, the loan costs
        loan * (rate + financing_spread) * years_between(previous day, day), where the rate
        is the previous day's `financing_series` value. This `financing` cost is taken off
        both `unhedged` and `hedged`. The loan is repaid on the close-out day, when every
        bond has matured: the period up to that day accrues (the close-out day included),
        and no financing accrues after it. `nav` and `loan` are stored in `out.attrs`.
        Without leverage there are no financing columns.

        Args:
            start: First day to report. Rows before it still feed the futures DV01
                regression and the roll dates, so the hedge can be on from the first
                day. None runs the whole market data. The first reported day has no
                previous day, so it has no P&L.

        Returns:
            A DataFrame indexed by date with the bond value, the Treasury yield the
            bonds are priced at (`treasury`), the bond DV01 (`bond_dv01`) and the DV01
            the hedge is sized on (`hedge_dv01`), the futures position, the daily P&L
            pieces and the cumulative `unhedged` and `hedged` P&L.
            `hedged` is the sum of the four columns `hedged_carry`, `hedged_rate`,
            `hedged_spread` and `hedged_cost`, plus `hedged_financing` when leverage
            is on (then `financing` is also a column, the daily cost of the loan).
            `portfolio_value` is the bond value
            plus coupon cash; `hedged_portfolio_value` is the starting value plus
            the hedged P&L. The bond columns are sums over the positions. `treasury`
            is the value-weighted average of the positions' Treasury yields. With more
            than one position, the columns `value[<name>]`, `bond_dv01[<name>]`,
            `bond_pnl[<name>]` and `treasury[<name>]` are added for each position.

        Raises:
            ValueError: If no futures DV01 estimate is possible (see futures_dv01()),
                no market row is on or after `start`, or an input column is NaN: `tsy` and
                `fut` on any row, and `rf`, the spread series and (with a curve) the curve
                columns from the first reported row on. The message names the column and date.
        """
        cfg = self.config
        contract = cfg.futures
        market = self.market
        positions = self.portfolio.positions
        curve = cfg.curve_series
        if curve is not None:  # the curve's market columns and tenors, read once for all days
            cols = curve_columns(curve)
            tenors = [CURVE_TENORS[sid] for sid in curve]
        first_row = 0 if start is None else market.index.searchsorted(pd.Timestamp(start))  # first row on or after start
        if start is not None and first_row >= len(market.index):
            raise ValueError(f"no market data on or after start {start!r}")
        # the inputs must be complete from the first reported day; tsy and fut also feed the DV01
        # regression, so they must be complete over the whole history
        checks = [("tsy", 0), ("fut", 0), ("rf", first_row), *((sid, first_row) for sid in self.portfolio.spread_series)]
        if curve is not None:
            checks += [(c, first_row) for c in cols]
        if cfg.leverage is not None:
            checks.append((cfg.financing_series, first_row))
        if cfg.yield_beta and curve is not None:  # the beta regression runs over every row, so the curve must be complete
            checks += [(c, 0) for c in cols]
        _check_no_nan(market, checks)
        # the curve read at each position's maturity on every row, once; the beta regression needs all rows
        paths = None if curve is None else [_treasury_path(market, p, cols, tenors) for p in positions]
        betas = None if not (cfg.yield_beta and curve is not None) else [
            _yield_beta(path, market["tsy"], cfg.dv01_window) for path in paths]
        fut_dv01 = futures_dv01(market, contract, cfg.dv01_window)
        last_fut_dv01 = fut_dv01.ffill()  # roll days with no estimate use the last one before them (no look-ahead)
        rolls = contract.roll_dates(market.index)
        close_out = self.portfolio.maturity  # the hedge is closed once the last bond has matured
        short = 0
        last_rebalance = None  # row number of the last rebalance
        rows = []
        prev_states = None  # each position's state on the previous day
        prev_day = None  # the futures price, Treasury yield, date and financing rate on the previous day
        nav = loan = None  # set on the first reported day when leverage is on

        for i, (date, r) in enumerate(market.iterrows()):
            if i < first_row:  # before start: only the futures DV01 history above uses these rows
                continue
            pieces, states = [], []
            for k, position in enumerate(positions):
                if curve is None:
                    treasury = r.tsy
                else:  # the Treasury yield at the bond's remaining maturity, read off the curve for this day
                    treasury = paths[k][i]
                piece, state = _position_day(position, date, treasury, r[position.spread_series],
                                             None if prev_states is None else prev_states[k])
                pieces.append(piece)
                states.append(state)

            def total(key: str) -> float:
                return sum(p[key] for p in pieces)

            value = total("value")
            b_dv01 = total("bond_dv01")
            # the hedge is sized on the whole portfolio's DV01, each bond scaled by its beta (1.0 unless yield_beta)
            h_dv01 = sum(p["bond_dv01"] * (1.0 if betas is None else betas[k][i]) for k, p in enumerate(pieces))
            # value-weighted average yield and Treasury yield of the bonds still held;
            # a plain mean once all have matured
            values = [p["value"] for p in pieces]
            if value > 0:
                y = sum(v * p["yield_"] for v, p in zip(values, pieces)) / value
                treas = sum(v * p["treasury"] for v, p in zip(values, pieces)) / value
            else:
                y = sum(p["yield_"] for p in pieces) / len(pieces)
                treas = sum(p["treasury"] for p in pieces) / len(pieces)

            fin = 0.0  # financing cost of the loan since the previous day, $
            if cfg.leverage is not None:
                if loan is None:  # the first reported day sets NAV, and the loan stays fixed from then on
                    nav = value / cfg.leverage
                    loan = value - nav
                # the rate is the previous day's: no look-ahead. The loan is repaid on the close-out day, so
                # the period from the previous day accrues only up to close_out, and nothing after it.
                if prev_day is not None and prev_day["date"] < close_out:
                    end = min(date, close_out)
                    fin = loan * (prev_day["rate"] + cfg.financing_spread) * years_between(prev_day["date"], end)

            fut_pnl = cost = 0.0
            if prev_day is not None:
                d_fut = r.fut - prev_day["fut"]
                if date in rolls and short != 0:  # no position, no P&L; the raw change is the gap between two contracts, so use the yield-implied change
                    d_fut = -last_fut_dv01.loc[date] / contract.point_value * (r.tsy - prev_day["tsy"]) * 10_000
                fut_pnl = -short * d_fut * contract.point_value

            due = last_rebalance is None or i - last_rebalance >= cfg.rebalance_every
            all_matured = date >= close_out
            # held into the roll: closed and reopened. Not on the close-out day: that day's real trade is
            # just closing the old contract, which the close-out charge below already covers.
            roll_held = date in rolls and short != 0 and cfg.charge_rolls and not all_matured
            if due and pd.notna(fut_dv01.loc[date]):
                new_short = contracts_to_short(h_dv01, fut_dv01.loc[date])
                if roll_held:  # the roll and the rebalance are one set of trades: close |short|, open |new_short|
                    cost += (abs(short) + abs(new_short)) * cfg.cost_per_contract
                else:
                    cost += abs(new_short - short) * cfg.cost_per_contract
                short = new_short
                last_rebalance = i
            else:
                if roll_held:  # no rebalance today: the roll alone closes and reopens the same contracts
                    cost += 2 * abs(short) * cfg.cost_per_contract
                if all_matured and short != 0:  # close the hedge on the maturity day, not at the next scheduled rebalance
                    cost += abs(short) * cfg.cost_per_contract
                    short = 0

            row = dict(date=date, value=value, fut=r.fut, rf=r.rf, yield_=y, treasury=treas, bond_dv01=b_dv01,
                       hedge_dv01=h_dv01, contracts_short=short, roll=date in rolls, bond_pnl=total("bond_pnl"),
                       time_pnl=total("time_pnl"), rate_pnl=total("rate_pnl"), spread_pnl=total("spread_pnl"),
                       carry=total("carry"), fut_pnl=fut_pnl, cost=cost)
            if cfg.leverage is not None:
                row["financing"] = fin
            for position, p in zip(positions, pieces):  # per-position columns only when there is more than one
                if len(positions) > 1:
                    row[f"value[{position.name}]"] = p["value"]
                    row[f"bond_dv01[{position.name}]"] = p["bond_dv01"]
                    row[f"bond_pnl[{position.name}]"] = p["bond_pnl"]
                    row[f"treasury[{position.name}]"] = p["treasury"]
            rows.append(row)
            prev_states = states
            prev_day = {"fut": r.fut, "tsy": r.tsy, "date": date,
                        "rate": r[cfg.financing_series] if cfg.leverage is not None else None}

        out = pd.DataFrame(rows).set_index("date")
        fin_cost = out["financing"] if cfg.leverage is not None else 0.0  # the loan's cost comes off both P&Ls
        out["unhedged"] = (out.bond_pnl + out.carry - fin_cost).cumsum()
        out["hedged"] = (out.bond_pnl + out.carry + out.fut_pnl - out.cost - fin_cost).cumsum()
        out["hedged_carry"] = (out.carry + out.time_pnl).cumsum()
        out["hedged_rate"] = (out.rate_pnl + out.fut_pnl).cumsum()
        out["hedged_spread"] = out.spread_pnl.cumsum()
        out["hedged_cost"] = (-out.cost).cumsum()
        if cfg.leverage is not None:
            out["hedged_financing"] = (-out.financing).cumsum()
            out.attrs.update(leverage=cfg.leverage, nav=nav, loan=loan)
        out["cash"] = out.carry.cumsum()  # coupons received, held as cash
        out["portfolio_value"] = out.value + out.cash  # unhedged: bond value + cash
        out["hedged_portfolio_value"] = out.value.iloc[0] + out.hedged  # bond + cash + futures P&L - costs
        position_cols = [c for c in out.columns if c.startswith(("value[", "bond_dv01[", "bond_pnl[", "treasury["))]
        return out[[c for c in out.columns if c not in position_cols] + position_cols]
