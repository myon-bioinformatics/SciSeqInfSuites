"""Tests for ssislib.tetris_piece_gravity_reference."""

import math
import unittest

from ssislib.tetris_piece_gravity_reference import (
    free_fall_center,
    time_to_lock,
    velocity_at_lock,
)


class TetrisPieceGravityReferenceTests(unittest.TestCase):
    def test_free_fall_closed_form_before_lock(self) -> None:
        y0, v0, g = 0.0, 0.0, 10.0
        t = 1.0
        row = free_fall_center(t, y0_m=y0, v0_mps=v0, g_mps2=g, lock_height_m=100.0)
        self.assertAlmostEqual(row["y_m"], y0 + v0 * t + 0.5 * g * t * t, places=12)
        self.assertAlmostEqual(row["vy_mps"], v0 + g * t, places=12)
        self.assertEqual(row["locked"], 0.0)

    def test_time_and_velocity_at_lock(self) -> None:
        y0, v0, g, y_lock = 0.0, 0.0, 10.0, 20.0
        timing = time_to_lock(y0_m=y0, v0_mps=v0, g_mps2=g, lock_height_m=y_lock)
        expected_t = math.sqrt(2.0 * y_lock / g)
        self.assertAlmostEqual(timing["time_to_lock_s"], expected_t, places=12)
        impact = velocity_at_lock(y0_m=y0, v0_mps=v0, g_mps2=g, lock_height_m=y_lock)
        self.assertAlmostEqual(
            impact["velocity_at_lock_mps"], g * expected_t, places=12
        )
        # Energy check: v² = 2 g Δy from rest.
        self.assertAlmostEqual(
            impact["velocity_at_lock_mps"] ** 2, 2.0 * g * y_lock, places=10
        )

    def test_inelastic_lock_clamps_velocity(self) -> None:
        locked = free_fall_center(
            10.0,
            y0_m=0.0,
            v0_mps=0.0,
            g_mps2=10.0,
            lock_height_m=5.0,
            inelastic_lock=True,
        )
        self.assertEqual(locked["locked"], 1.0)
        self.assertAlmostEqual(locked["y_m"], 5.0, places=12)
        self.assertAlmostEqual(locked["vy_mps"], 0.0, places=12)
        self.assertGreater(locked["impact_speed_mps"], 0.0)

        elasticish = free_fall_center(
            10.0,
            y0_m=0.0,
            v0_mps=0.0,
            g_mps2=10.0,
            lock_height_m=5.0,
            inelastic_lock=False,
        )
        self.assertAlmostEqual(
            elasticish["vy_mps"], elasticish["impact_speed_mps"], places=12
        )

    def test_already_at_lock(self) -> None:
        row = time_to_lock(y0_m=5.0, lock_height_m=5.0)
        self.assertEqual(row["time_to_lock_s"], 0.0)
        self.assertEqual(row["already_locked"], 1.0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            free_fall_center(-1.0)
        with self.assertRaises(ValueError):
            free_fall_center(0.0, g_mps2=0.0)
        with self.assertRaises(ValueError):
            free_fall_center(0.0, inelastic_lock="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            time_to_lock(y0_m=math.nan)


if __name__ == "__main__":
    unittest.main()
