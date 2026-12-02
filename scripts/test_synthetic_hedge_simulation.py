import importlib.util
from pathlib import Path
import unittest

import pandas as pd

SCRIPT = Path(__file__).with_name("synthetic_hedge_simulation.py")
SPEC = importlib.util.spec_from_file_location("synthetic_hedge_simulation", SCRIPT)
simulation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(simulation)


class SyntheticHedgeSimulationTests(unittest.TestCase):
    def test_builds_four_year_scenario_and_redeems_bond_at_maturity(self):
        results = simulation.run_simulation()

        self.assertEqual(results["year"].tolist(), [0, 1, 2, 3, 4])
        self.assertAlmostEqual(results.loc[0, "bond_value"], simulation.FACE_VALUE)
        self.assertEqual(results.loc[4, "bond_value"], 0)
        self.assertEqual(results.loc[4, "principal_return"], simulation.FACE_VALUE)
        self.assertEqual(results["coupon_cash"].sum(), simulation.FACE_VALUE * simulation.COUPON_RATE * 4)

    def test_hedge_pnl_uses_short_contracts_and_rebalance_costs(self):
        results = simulation.run_simulation()

        self.assertGreater(results["contracts_short_after_rebalance"].iloc[0], 0)
        self.assertGreater(results.loc[2, "futures_pnl"], 0)
        expected_hedged_pnl = (
            results["unhedged_pnl"]
            + results["futures_pnl"].cumsum()
            - results["rebalance_cost"].cumsum()
        )
        pd.testing.assert_series_equal(results["hedged_pnl"], expected_hedged_pnl, check_names=False)


if __name__ == "__main__":
    unittest.main()