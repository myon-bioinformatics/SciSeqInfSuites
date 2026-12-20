"""Scientific acceptance of radioactive half-life closed forms."""

import math
import unittest

from ssislib.radioactive_half_life_reference import (
    decay_activity,
    half_life,
    remaining_quantity,
    remaining_quantity_from_half_life,
)


class RadioactiveHalfLifeReferenceTests(unittest.TestCase):
    def test_half_life_hand_identity(self):
        decay = 0.2
        self.assertAlmostEqual(half_life(decay), math.log(2.0) / decay, places=15)
        remaining = remaining_quantity(1000.0, decay, half_life(decay))
        self.assertAlmostEqual(remaining, 500.0, places=12)
        self.assertAlmostEqual(decay_activity(decay, 500.0), 100.0, places=15)

    def test_remaining_quantity_decreases_and_activity_is_nonnegative(self):
        decay = 0.05
        early = remaining_quantity(200.0, decay, 1.0)
        later = remaining_quantity(200.0, decay, 8.0)
        self.assertLess(later, early)
        self.assertLess(early, 200.0)
        self.assertGreaterEqual(decay_activity(decay, later), 0.0)
        self.assertAlmostEqual(remaining_quantity(0.0, decay, 3.0), 0.0, places=15)

    def test_exponential_and_half_life_forms_match(self):
        initial, decay, time = 80.0, 0.07, 11.0
        from_lambda = remaining_quantity(initial, decay, time)
        from_half = remaining_quantity_from_half_life(initial, half_life(decay), time)
        self.assertAlmostEqual(from_lambda, from_half, places=12)
        activity = decay_activity(decay, from_lambda)
        self.assertAlmostEqual(activity, decay * from_lambda, places=15)
        self.assertAlmostEqual(
            remaining_quantity_from_half_life(initial, half_life(decay), 2.0 * half_life(decay)),
            initial / 4.0,
            places=12,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            half_life(0.0)
        with self.assertRaises(ValueError):
            remaining_quantity(-1.0, 0.1, 1.0)
        with self.assertRaises(ValueError):
            remaining_quantity(10.0, 0.1, -1.0)
        with self.assertRaises(ValueError):
            remaining_quantity_from_half_life(10.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            decay_activity(0.1, -2.0)
        with self.assertRaises(ValueError):
            half_life(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            remaining_quantity(10.0, float("nan"), 1.0)


if __name__ == "__main__":
    unittest.main()
