"""Scientific acceptance of ideal diode / bridge rectifier closed forms."""

import unittest

from ssislib.rectifier_diode_reference import (
    ideal_bridge_rectifier,
    ideal_half_wave_rectifier,
)


class RectifierDiodeReferenceTests(unittest.TestCase):
    def test_half_wave_ideal_and_forward_drop(self) -> None:
        self.assertAlmostEqual(ideal_half_wave_rectifier(5.0)["v_out_v"], 5.0, places=15)
        self.assertAlmostEqual(ideal_half_wave_rectifier(-3.0)["v_out_v"], 0.0, places=15)
        out = ideal_half_wave_rectifier(1.0, v_forward_v=0.7)
        self.assertAlmostEqual(out["v_out_v"], 0.3, places=15)
        blocked = ideal_half_wave_rectifier(0.5, v_forward_v=0.7)
        self.assertAlmostEqual(blocked["v_out_v"], 0.0, places=15)
        self.assertEqual(blocked["conducting"], 0.0)

    def test_bridge_absolute_value_and_two_drops(self) -> None:
        self.assertAlmostEqual(ideal_bridge_rectifier(-4.0)["v_out_v"], 4.0, places=15)
        self.assertAlmostEqual(ideal_bridge_rectifier(4.0)["v_out_v"], 4.0, places=15)
        out = ideal_bridge_rectifier(-5.0, v_forward_v=0.7)
        self.assertAlmostEqual(out["v_out_v"], 5.0 - 1.4, places=12)
        dead = ideal_bridge_rectifier(1.0, v_forward_v=0.7)
        self.assertAlmostEqual(dead["v_out_v"], 0.0, places=15)

    def test_invalid_domains(self) -> None:
        with self.assertRaises(ValueError):
            ideal_half_wave_rectifier(1.0, v_forward_v=-0.1)
        with self.assertRaises(ValueError):
            ideal_bridge_rectifier(float("nan"))


if __name__ == "__main__":
    unittest.main()
