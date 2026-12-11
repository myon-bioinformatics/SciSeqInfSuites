"""Tests for ssislib.semicircular_rail."""

import math
import unittest

from ssislib.semicircular_rail import semicircular_rail_ranges


class SemicircularRailTests(unittest.TestCase):
    def test_high_speed_ratio_approaches_sqrt_3(self) -> None:
        low = semicircular_rail_ranges(v0_m_s=8.0, radius_m=1.0, g_m_s2=9.8)
        high = semicircular_rail_ranges(v0_m_s=100.0, radius_m=1.0, g_m_s2=9.8)

        self.assertTrue(low["reaches_top"])
        self.assertTrue(low["energy_conserved"])
        self.assertTrue(high["reaches_top"])
        self.assertLess(low["range_ratio"], math.sqrt(3.0))
        self.assertAlmostEqual(high["range_ratio"], math.sqrt(3.0), places=2)

    def test_insufficient_speed_does_not_reach_top(self) -> None:
        res = semicircular_rail_ranges(v0_m_s=5.0, radius_m=1.0, g_m_s2=9.8)
        self.assertFalse(res["reaches_top"])
        self.assertIsNone(res["range_top_m"])
        self.assertIsNone(res["range_ratio"])

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            semicircular_rail_ranges(v0_m_s=-1.0)
        with self.assertRaises(ValueError):
            semicircular_rail_ranges(radius_m=0.0)
        with self.assertRaises(ValueError):
            semicircular_rail_ranges(g_m_s2=float("nan"))


if __name__ == "__main__":
    unittest.main()
