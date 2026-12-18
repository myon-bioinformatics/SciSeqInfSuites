"""Tests for ssislib.geared_five_bar_reference."""

import math
import unittest

from ssislib.geared_five_bar_reference import (
    DEFAULT_TEETH,
    pen_position,
    phase_offset_rad,
    sample_path,
)


class GearedFiveBarReferenceTests(unittest.TestCase):
    def test_phase_offset_half_turn(self) -> None:
        self.assertAlmostEqual(phase_offset_rad(0.0), 0.0, places=12)
        self.assertAlmostEqual(
            phase_offset_rad(DEFAULT_TEETH / 2), math.pi, places=12
        )

    def test_zero_slip_traces_vertical_line(self) -> None:
        path = sample_path(slipped_teeth=0.0, samples=72)
        self.assertLess(path["max_abs_x_m"], 1e-9)
        self.assertGreater(path["max_abs_y_m"], path["max_abs_x_m"])

    def test_eight_slip_figure_eight_antisymmetry(self) -> None:
        path = sample_path(slipped_teeth=8.0, samples=72)
        # Half-turn of the drive: left-right map x → −x with y unchanged.
        self.assertLess(abs(path["half_turn_x_sum_m"]), 1e-9)
        self.assertLess(abs(path["half_turn_y_diff_m"]), 1e-9)
        self.assertLess(abs(path["mean_x_m"]), 0.05)
        # Elevated ∞: opposing lobes cancel signed area; midline crossed twice.
        self.assertLess(abs(path["signed_area_m2"]), 1e-6)
        self.assertGreaterEqual(path["x_zero_crossings"], 2.0)
        self.assertGreater(path["max_abs_x_m"], 0.1)
        self.assertGreater(path["mean_y_m"], 0.5)

    def test_pen_position_keys(self) -> None:
        row = pen_position(0.3, slipped_teeth=2.0)
        self.assertIn("x_m", row)
        self.assertIn("y_m", row)
        self.assertAlmostEqual(row["phase_offset_rad"], phase_offset_rad(2.0), places=12)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            phase_offset_rad(0.0, teeth=1)
        with self.assertRaises(ValueError):
            pen_position(0.0, crank_m=-1.0)
        with self.assertRaises(ValueError):
            pen_position(0.0, assembly=0)
        with self.assertRaises(ValueError):
            sample_path(samples=3)


if __name__ == "__main__":
    unittest.main()
