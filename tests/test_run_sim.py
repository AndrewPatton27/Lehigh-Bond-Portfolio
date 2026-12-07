"""Tests for scripts/sims/run_sim.py: the script's settings, main() wiring, and a check against the frozen old script.

The logic itself is tested in tests/test_sim_*.py. All data is synthetic: no FRED or Yahoo calls are made.
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; must be set before sim imports pyplot

import numpy as np
import pandas as pd
import pytest

from bonds.bond import Bond
from sim import CURVE_TENORS, DEFAULT_CURVE, ZF
from sim.curve import curve_columns

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    """Load a file as a module without putting its folder on sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load("run_sim_script", ROOT / "scripts" / "sims" / "run_sim.py")
legacy = _load("legacy_sim_v1", ROOT / "tests" / "legacy_sim_v1.py")


def make_market(n=130, start="2024-01-02", seed=0):
    """Synthetic market data with the futures price moving -$80 per bp of tsy (the spread column is named as the script's)."""
    idx = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    d_y = rng.normal(0, 0.0005, n)  # ~5bp a day
    d_y[0] = 0
    tsy = 0.04 + np.cumsum(d_y)
    spread = 0.01 + np.cumsum(np.r_[0, rng.normal(0, 0.0001, n - 1)])
    fut = 110 - np.cumsum(d_y) * 10_000 * 80 / ZF.point_value
    data = {"tsy": tsy, script.SPREAD_SERIES: spread, "rf": 0.05, "fut": fut}
    # curve points: tsy plus 10bp per year of tenor, so the curve is upward sloping
    for sid, col in zip(DEFAULT_CURVE, curve_columns(DEFAULT_CURVE)):
        data[col] = tsy + 0.001 * CURVE_TENORS[sid]
    return pd.DataFrame(data, index=idx)


class TestSettings:
    def test_window(self):
        assert (script.START, script.END) == ("2020-01-02", "2025-01-02")

    def test_curve_is_default_curve(self):
        assert script.CURVE_SERIES == DEFAULT_CURVE

    def test_bond_is_made_up_5pct_bond_five_years_from_start(self):
        bond = script.BOND
        assert bond.name == "Example Corp 5% 2025"  # the name Bond builds from issuer, coupon and maturity year
        assert bond.coupon == 0.05 and bond.face == 100_000
        assert pd.Timestamp(bond.maturity) == pd.Timestamp("2025-01-02")  # Bond stores a datetime.date

    def test_market_settings_agree_with_zf(self):
        assert script.TREASURY_SERIES == ZF.treasury_series == "DGS5"
        assert script.FUTURES_TICKER == ZF.ticker == "ZF=F"
        assert script.SPREAD_SERIES == "BAA10Y"

    def test_hedge_settings(self):
        assert script.REBALANCE_EVERY == 21
        assert script.COST_PER_CONTRACT == 2.50
        assert script.CHARGE_ROLLS is True

    def test_paths(self):
        assert script.OUTPUT_DIR == ROOT / "outputs" / "sims" / "run_sim"
        assert script.CACHE_DIR == ROOT / "data" / "raw"


class TestMain:
    def test_main_writes_results_and_charts(self, tmp_path, monkeypatch):
        market = make_market()
        calls = {}

        def fake_load(start, end, spread, treasury, ticker, cache_dir=None, curve_series=None, **kwargs):
            calls.update(start=start, end=end, spread=spread, treasury=treasury, ticker=ticker, cache_dir=cache_dir,
                         curve_series=curve_series)
            return market

        monkeypatch.setattr(script, "load_market_data", fake_load)
        monkeypatch.setattr(script, "OUTPUT_DIR", tmp_path / "run_sim")
        monkeypatch.setattr(matplotlib.pyplot, "show", lambda: None)
        script.main()
        matplotlib.pyplot.close("all")

        out_dir = tmp_path / "run_sim"
        assert (out_dir / "sim_results.csv").exists()
        assert (out_dir / "pnl.png").exists() and (out_dir / "pnl_breakdown.png").exists()
        saved = pd.read_csv(out_dir / "sim_results.csv", index_col=0, parse_dates=True)
        assert len(saved) == len(market) and {"hedged", "unhedged"} <= set(saved.columns)
        assert calls == {"start": script.START, "end": script.END, "spread": "BAA10Y", "treasury": "DGS5",
                         "ticker": "ZF=F", "cache_dir": script.CACHE_DIR, "curve_series": script.CURVE_SERIES}

    def test_run_matches_frozen_old_script(self, monkeypatch):
        # The old script read the spread from a column named `oas`; give it the same bond and data.
        # The old script priced off DGS5 only and charged no roll cost, so turn both off for this comparison.
        monkeypatch.setattr(script, "CURVE_SERIES", None)
        monkeypatch.setattr(script, "CHARGE_ROLLS", False)
        market = make_market()
        monkeypatch.setattr(legacy, "BOND", script.BOND)
        old = legacy.run_sim(market.rename(columns={script.SPREAD_SERIES: "oas"}))
        new = script.run(market)
        # the `treasury` column is new, so compare the columns the old script had
        pd.testing.assert_frame_equal(new[old.columns], old, check_exact=False, rtol=0, atol=1e-6)

    def test_charge_rolls_setting_reaches_engine(self, monkeypatch):
        market = make_market()  # the synthetic data has an April roll with a short open
        # the script's $100k bond rounds to no contracts here, so use a larger face for the short to exist
        monkeypatch.setattr(script, "BOND", Bond("Example Corp", 0.05, script.BOND.maturity, face=50_000_000))
        charged = script.run(market)
        monkeypatch.setattr(script, "CHARGE_ROLLS", False)
        free = script.run(market)
        assert charged.cost.sum() > free.cost.sum()

    def test_curve_on_prices_differently_from_flat_dgs5(self, monkeypatch):
        market = make_market()
        curve_on = script.run(market)
        monkeypatch.setattr(script, "CURVE_SERIES", None)
        curve_off = script.run(market)
        # the synthetic curve sits above tsy at every tenor, so the bond's pricing yield (and value) differs
        assert not np.allclose(curve_on["value"], curve_off["value"])
