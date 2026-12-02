import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

SCRIPT = Path(__file__).with_name("1msimulation.py")
SPEC = importlib.util.spec_from_file_location("msimulation", SCRIPT)
simulation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(simulation)


class SimulationTests(unittest.TestCase):
    def test_market_data_loader_aligns_rates_and_futures_and_converts_rates(self):
        dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
        treasury = pd.Series([1.5, 1.6], index=dates, name="DGS5")
        spread = pd.Series([0.8, 0.9], index=dates, name="BAA10Y")
        futures = pd.DataFrame({"Close": [110.0, 110.5]}, index=dates)
        download = Mock(return_value=futures)
        fake_yfinance = SimpleNamespace(download=download)

        with patch.object(simulation, "get_series", side_effect=[treasury, spread]), patch.dict(
            "sys.modules", {"yfinance": fake_yfinance}
        ):
            data = simulation.load_market_data()

        self.assertAlmostEqual(data.loc[dates[0], "treasury_yield"], 0.015)
        self.assertAlmostEqual(data.loc[dates[0], "credit_spread"], 0.008)
        self.assertEqual(data.loc[dates[1], "futures_price"], 110.5)
        self.assertEqual(download.call_args.kwargs["end"], "2025-01-03")

    def test_rising_market_yield_reduces_unhedged_bond_value(self):
        dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
        data = pd.DataFrame(
            {
                "treasury_yield": [0.05, 0.06],
                "credit_spread": [0.0, 0.0],
                "futures_price": [110.0, 109.0],
            },
            index=dates,
        )

        results = simulation.run_sim(data)

        self.assertAlmostEqual(results["bond_value"].iloc[0], simulation.FACE_VALUE)
        self.assertLess(results["bond_value"].iloc[1], results["bond_value"].iloc[0])
        self.assertLess(results["pnl"].iloc[1], 0)

    def test_coupon_cash_and_maturity_principal_are_counted_once(self):
        dates = pd.to_datetime(["2020-01-02", "2020-07-02", "2025-01-02"])
        data = pd.DataFrame(
            {
                "treasury_yield": [0.05, 0.05, 0.05],
                "credit_spread": [0.0, 0.0, 0.0],
                "futures_price": [110.0, 110.0, 110.0],
            },
            index=dates,
        )

        results = simulation.run_sim(data)

        self.assertAlmostEqual(results["portfolio_value"].iloc[0], 100_000)
        self.assertEqual(results["coupon_income"].iloc[1], 2_500)
        self.assertEqual(results["principal_return"].iloc[-1], 100_000)
        self.assertEqual(results["coupon_income"].sum(), 25_000)
        self.assertEqual(results["bond_value"].iloc[-1], 0)
        self.assertEqual(results["portfolio_value"].iloc[-1], 125_000)
        self.assertAlmostEqual(results["pnl"].iloc[-1], 25_000)

    def test_futures_dv01_uses_rolling_history_without_backfilling(self):
        dates = pd.date_range("2020-01-02", periods=4)
        data = pd.DataFrame(
            {
                "treasury_yield": [0.05, 0.0501, 0.0503, 0.0504],
                "futures_price": [110.0, 109.99, 109.97, 109.96],
            },
            index=dates,
        )

        estimate = simulation.futures_dv01(data, window=2)

        self.assertTrue(estimate.iloc[:2].isna().all())
        self.assertAlmostEqual(estimate.iloc[2], 10.0)
        self.assertAlmostEqual(estimate.iloc[3], 10.0)

    def test_hedged_pnl_includes_short_futures_gains_and_rebalance_costs(self):
        dates = pd.date_range("2020-01-02", periods=5)
        data = pd.DataFrame(
            {
                "treasury_yield": [0.05, 0.0501, 0.0503, 0.0504, 0.0506],
                "credit_spread": [0.0] * 5,
                "futures_price": [110.0, 109.99, 109.97, 109.96, 109.94],
            },
            index=dates,
        )

        results = simulation.run_sim(data, futures_window=2, rebalance_every=1)

        self.assertGreater(results["contracts_held"].iloc[3], 0)
        self.assertGreater(results["futures_pnl"].iloc[3], 0)
        self.assertGreater(results["hedged_pnl"].iloc[-1], results["pnl"].iloc[-1])
        expected = (
            results["pnl"]
            + results["futures_pnl"].cumsum()
            - results["transaction_cost"].cumsum()
        )
        pd.testing.assert_series_equal(results["hedged_pnl"], expected, check_names=False)

    def test_run_sim_requires_treasury_and_spread_columns(self):
        data = pd.DataFrame({"treasury_yield": [0.05]}, index=pd.to_datetime(["2020-01-02"]))

        with self.assertRaisesRegex(ValueError, "credit_spread"):
            simulation.run_sim(data)


if __name__ == "__main__":
    unittest.main()