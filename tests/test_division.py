"""Every division in the pricing and risk code is guarded against a zero divisor."""
import pytest

from bonds import risk, valuation


class TestZeroDivisors:
    @pytest.mark.parametrize("freq", [0, -1, -2])
    def test_cash_flows_freq(self, freq):
        """freq divides the coupon and the payment step."""
        with pytest.raises(ValueError, match="freq"):
            valuation.cash_flows(0.05, 10, freq=freq)

    @pytest.mark.parametrize("freq", [0, -1])
    @pytest.mark.parametrize("func,args", [
        (valuation.bond_price, (100, 0.05, 10, 0.05)),
        (risk.dv01, (100, 0.05, 10, 0.05)),
        (risk.dv01_linear, (100, 0.05, 10, 0.05)),
        (risk.modified_duration, (0.05, 10, 0.05)),
        (valuation.ytm, (95, 0.05, 10)),
    ])
    def test_freq_in_every_public_function(self, func, args, freq):
        with pytest.raises(ValueError):
            func(*args, freq=freq)

    @pytest.mark.parametrize("compounding", [0, -1, -4])
    def test_present_value_compounding(self, compounding):
        """compounding divides the yield."""
        with pytest.raises(ValueError, match="compounding"):
            valuation.present_value(valuation.cash_flows(0.05, 10), 0.05, compounding)

    @pytest.mark.parametrize("compounding", [1, 2, 4])
    def test_present_value_base_of_zero(self, compounding):
        """1 + yield / compounding is 0 at yield = -compounding, and the factor divides by it."""
        with pytest.raises(ValueError, match="yield"):
            valuation.present_value(valuation.cash_flows(0.05, 10), -compounding, compounding)

    @pytest.mark.parametrize("freq", [1, 2, 4])
    def test_duration_base_of_zero(self, freq):
        with pytest.raises(ValueError, match="yield"):
            risk.modified_duration(0.05, 10, -freq, freq)

    def test_duration_cash_flows_sum_to_zero(self):
        """Duration divides by the discounted cash flows, which are all 0 for face 0."""
        cf = valuation.cash_flows(0.05, 10, face=0)
        with pytest.raises(ValueError, match="sum to 0"):
            risk._modified_duration(cf, 0.05, 2)

    @pytest.mark.parametrize("epsilon", [0, -1e-4])
    def test_dv01_epsilon(self, epsilon):
        """DV01 divides by 2 * epsilon."""
        with pytest.raises(ValueError, match="epsilon"):
            risk.dv01(100, 0.05, 10, 0.05, epsilon=epsilon)


class TestZeroFace:
    def test_dv01_linear_returns_zero(self):
        assert risk.dv01_linear(0, 0.05, 10, 0.05) == 0.0

    def test_dv01_returns_zero(self):
        assert risk.dv01(0, 0.05, 10, 0.05) == 0

    def test_bond_value_returns_zero(self):
        assert valuation.bond_price(0, 0.05, 10, 0.05) == 0
