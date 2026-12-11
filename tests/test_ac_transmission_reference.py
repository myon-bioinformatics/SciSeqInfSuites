import unittest

from ssislib import ac_transmission_reference as ref


class AcTransmissionReferenceTests(unittest.TestCase):
    def test_step_up_reduces_loss_by_voltage_ratio_squared(self):
        low = ref.transmission_loss(1000.0, 100.0, 2.0)
        high = ref.transmission_loss(1000.0, 1000.0, 2.0)
        self.assertAlmostEqual(low["current_a"], 10.0, places=12)
        self.assertAlmostEqual(low["loss_w"], 200.0, places=12)
        self.assertAlmostEqual(high["loss_w"], 2.0, places=12)
        self.assertAlmostEqual(low["loss_w"] / high["loss_w"], 100.0, places=12)

    def test_ideal_transformer_conserves_power(self):
        tx = ref.ideal_transformer(100.0, 100, 1000, i_primary=10.0)
        self.assertAlmostEqual(tx["v_secondary"], 1000.0, places=12)
        self.assertAlmostEqual(tx["i_secondary"], 1.0, places=12)
        self.assertAlmostEqual(tx["v_secondary"] * tx["i_secondary"], tx["power_w"], places=12)

    def test_rejects_invalid_inputs(self):
        for bad in (0.0, -10.0, float("nan"), True):
            with self.assertRaises(ValueError):
                ref.transmission_loss(100.0, bad, 1.0)
            with self.assertRaises(ValueError):
                ref.ideal_transformer(100.0, bad, 10.0)


if __name__ == "__main__":
    unittest.main()
