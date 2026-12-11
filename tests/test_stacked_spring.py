"""Tests for ssislib.stacked_spring."""

import math
import unittest

from ssislib.stacked_spring import stacked_spring_cycle


class StackedSpringTests(unittest.TestCase):
    def test_recollides_at_natural_length_and_reverses_over_two_periods(self) -> None:
        res = stacked_spring_cycle(mass_kg=1.0, k_n_m=40.0, g_m_s2=9.8, steps_per_period=200)
        self.assertAlmostEqual(res["collision_x_upper_m"], 0.0, places=5)
        self.assertAlmostEqual(res["collision_x_lower_m"], 0.0, places=5)
        self.assertAlmostEqual(res["collision_v_upper_before_m_s"], -res["v_sep_m_s"], places=5)
        self.assertAlmostEqual(res["collision_v_lower_before_m_s"], res["v_sep_m_s"], places=5)

        # At t = 2T, both return to natural length x = 0.
        xu2, _vu2, xl2, _vl2 = res["y"][-1]
        self.assertAlmostEqual(xu2, 0.0, places=4)
        self.assertAlmostEqual(xl2, 0.0, places=4)

        # Initial compression satisfies energy conservation: 0.5*k*d^2 = m*v_sep^2 + 2*m*g*d.
        d = res["initial_compression_m"]
        lhs = 0.5 * res["k_n_m"] * d * d
        rhs = res["mass_kg"] * res["v_sep_m_s"] ** 2 + 2.0 * res["mass_kg"] * res["g_m_s2"] * d
        self.assertTrue(math.isclose(lhs, rhs, rel_tol=1e-12))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            stacked_spring_cycle(mass_kg=0.0)
        with self.assertRaises(ValueError):
            stacked_spring_cycle(k_n_m=-5.0)
        with self.assertRaises(ValueError):
            stacked_spring_cycle(steps_per_period=10)


if __name__ == "__main__":
    unittest.main()
