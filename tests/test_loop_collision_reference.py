"""Tests for ssislib.loop_collision_reference."""

import math
import unittest

from ssislib.loop_collision_reference import loop_state, min_release_height


class LoopCollisionReferenceTests(unittest.TestCase):
    def test_elastic_needs_one_quarter_height_of_inelastic_for_equal_masses(self) -> None:
        h_elastic = min_release_height(2.0, mass_a_kg=1.0, mass_b_kg=1.0, restitution=1.0)
        h_inelastic = min_release_height(2.0, mass_a_kg=1.0, mass_b_kg=1.0, restitution=0.0)
        self.assertAlmostEqual(h_elastic, 5.0, places=12)
        self.assertAlmostEqual(h_inelastic, 20.0, places=12)
        self.assertAlmostEqual(h_elastic / h_inelastic, 0.25, places=12)

    def test_single_coaster_threshold_is_2_5_r(self) -> None:
        for e in (0., 0.5, 1.):
            h_single = min_release_height(1.2, mass_a_kg=2.0, mass_b_kg=0.0, restitution=e)
            self.assertAlmostEqual(h_single, 3.0, places=12)
            state = loop_state(2.9, 1.2, mass_b_kg=0.0, restitution=e)
            self.assertEqual(state["v_launch_mps"], state["v_pre_mps"])
            self.assertFalse(state["clears_loop"])
        self.assertEqual(min_release_height(2., mass_a_kg=1e308, mass_b_kg=1e308), 5.)

    def test_loop_state_clears_above_threshold_and_detaches_below(self) -> None:
        ok = loop_state(5.1, 2.0, mass_a_kg=1.0, mass_b_kg=1.0, restitution=1.0)
        self.assertTrue(ok["clears_loop"])
        self.assertIsNone(ok["detach_angle_deg"])
        self.assertGreater(float(ok["top_normal_over_mg"]), 0.0)

        mid = loop_state(4.0, 2.0, mass_a_kg=1.0, mass_b_kg=1.0, restitution=1.0)
        self.assertFalse(mid["clears_loop"])
        self.assertIsNotNone(mid["detach_angle_deg"])
        self.assertGreater(float(mid["detach_angle_deg"]), 90.0)
        self.assertLess(float(mid["detach_angle_deg"]), 180.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            min_release_height(0.0)
        with self.assertRaises(ValueError):
            min_release_height(1.0, restitution=1.2)
        with self.assertRaises(ValueError):
            loop_state(True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            loop_state(1.0, 1.0, gravity=math.nan)


if __name__ == "__main__":
    unittest.main()
