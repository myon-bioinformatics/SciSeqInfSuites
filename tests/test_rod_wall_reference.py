import math
import unittest

from ssislib import rod_wall_reference as ref


class RodWallReferenceTests(unittest.TestCase):
    def test_equal_masses_separation_is_two_thirds(self):
        self.assertAlmostEqual(ref.separation_cos(1.0, 1.0, theta0=0.0), 2.0 / 3.0, places=12)
        state = ref.separation_state(1.0, 1.0, 1.5, g=9.8, theta0=0.0)
        self.assertAlmostEqual(state["y_a"], 1.0, places=12)
        self.assertAlmostEqual(state["v_cm_x"], 0.5 * state["v_bx"], places=12)

        # Energy conservation at separation
        ke = 0.5 * 1.0 * (state["v_ay"] ** 2) + 0.5 * 1.0 * (state["v_bx"] ** 2)
        pe = 1.0 * 9.8 * state["y_a"]
        self.assertAlmostEqual(ke + pe, state["total_energy"], places=12)

    def test_unequal_masses_satisfy_cubic_and_energy(self):
        for m_a, m_b in ((1.0, 2.0), (3.0, 1.0), (2.5, 0.7)):
            c = ref.separation_cos(m_a, m_b, theta0=0.2)
            r = m_b / m_a
            residual = (r - 1.0) * (c ** 3) + 3.0 * c - 2.0 * math.cos(0.2)
            self.assertAlmostEqual(residual, 0.0, places=11)

            impact = ref.floor_impact_and_apex(m_a, m_b, 2.0)
            self.assertGreater(impact["y_cm_max"], 0.0)
            self.assertLess(impact["v_ay_impact"], 0.0)

    def test_rejects_invalid_inputs(self):
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                ref.separation_cos(bad, 1.0)
        with self.assertRaises(ValueError):
            ref.separation_cos(1.0, 1.0, theta0=math.pi / 2)


if __name__ == "__main__":
    unittest.main()
