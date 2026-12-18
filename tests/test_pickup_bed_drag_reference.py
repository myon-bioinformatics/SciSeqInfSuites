"""Tests for ssislib.pickup_bed_drag_reference."""

import math
import unittest

from ssislib.pickup_bed_drag_reference import (
    momentum_deficit_drag_coefficient,
    tailgate_drag_estimates,
    tweet_claim_acceptance,
)


class PickupBedDragReferenceTests(unittest.TestCase):
    def test_tweet_claim_2d_large_3d_small(self) -> None:
        pack = tweet_claim_acceptance()
        self.assertGreaterEqual(float(pack["relative_delta_cd_2d"]), 0.20)
        self.assertGreaterEqual(float(pack["relative_delta_cd_3d_pct"]), 1.0)
        self.assertLessEqual(float(pack["relative_delta_cd_3d_pct"]), 8.0)
        self.assertTrue(pack["crude_2d_is_tens_of_percent"])
        self.assertTrue(pack["corrected_3d_in_1_to_8_pct"])
        self.assertTrue(pack["accepted"])
        self.assertLess(float(pack["cd_tailgate_up_2d"]), float(pack["cd_tailgate_down_2d"]))
        self.assertLess(float(pack["cd_tailgate_up_3d"]), float(pack["cd_tailgate_down_3d"]))

    def test_momentum_deficit_scales_with_wake(self) -> None:
        small = momentum_deficit_drag_coefficient(
            wake_height_m=0.3,
            freestream_mps=25.0,
            mean_wake_deficit_mps=5.0,
            reference_area_m2=2.0,
            reference_length_m=1.5,
        )
        large = momentum_deficit_drag_coefficient(
            wake_height_m=0.6,
            freestream_mps=25.0,
            mean_wake_deficit_mps=10.0,
            reference_area_m2=2.0,
            reference_length_m=1.5,
        )
        self.assertGreater(large["cd_section"], small["cd_section"])
        self.assertAlmostEqual(
            small["momentum_thickness_m"],
            0.3 * (5.0 / 25.0),
            places=15,
        )

    def test_tailgate_estimates_include_both_bands(self) -> None:
        row = tailgate_drag_estimates()
        self.assertGreater(row["relative_delta_cd_2d"], 0.3)
        self.assertGreater(row["relative_delta_cd_3d"], 0.0)
        self.assertLess(row["relative_delta_cd_3d"], row["relative_delta_cd_2d"])
        self.assertGreater(row["momentum_cd_down"], row["momentum_cd_up"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            momentum_deficit_drag_coefficient(
                wake_height_m=0.0,
                freestream_mps=10.0,
                mean_wake_deficit_mps=1.0,
                reference_area_m2=1.0,
                reference_length_m=1.0,
            )
        with self.assertRaises(ValueError):
            momentum_deficit_drag_coefficient(
                wake_height_m=0.5,
                freestream_mps=10.0,
                mean_wake_deficit_mps=12.0,
                reference_area_m2=1.0,
                reference_length_m=1.0,
            )
        with self.assertRaises(ValueError):
            tailgate_drag_estimates(finite_span_factor=1.5)
        with self.assertRaises(ValueError):
            tailgate_drag_estimates(cd_up_2d=-0.1)
        with self.assertRaises(ValueError):
            tweet_claim_acceptance(cd_down_2d=math.nan)


if __name__ == "__main__":
    unittest.main()
