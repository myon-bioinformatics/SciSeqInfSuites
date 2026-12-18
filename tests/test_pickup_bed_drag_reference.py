"""Tests for ssislib.pickup_bed_drag_reference."""

import math
import unittest

from ssislib.pickup_bed_drag_reference import bed_drag_coefficients, tweet_bands


class PickupBedDragReferenceTests(unittest.TestCase):
    def test_tweet_bands_match_ffss_acceptance(self) -> None:
        bands = tweet_bands()
        self.assertGreater(bands["two_d_relative_delta"], bands["two_d_band_lo"])
        self.assertLess(bands["two_d_relative_delta"], bands["two_d_band_hi"])
        self.assertGreaterEqual(bands["three_d_relative_delta"], bands["three_d_band_lo"])
        self.assertLessEqual(bands["three_d_relative_delta"], bands["three_d_band_hi"])

    def test_open_bed_has_more_drag(self) -> None:
        row = bed_drag_coefficients()
        self.assertGreater(row["cd_tailgate_down_2d"], row["cd_tailgate_up_2d"])
        self.assertGreater(row["cd_tailgate_down_3d"], row["cd_tailgate_up_3d"])
        self.assertGreater(row["relative_delta_cd_2d"], row["relative_delta_cd_3d"])
        self.assertGreater(row["drag_down_n"], row["drag_up_n"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bed_drag_coefficients(frontal_area_m2=0.0)
        with self.assertRaises(ValueError):
            bed_drag_coefficients(finite_span_factor=1.5)
        with self.assertRaises(ValueError):
            bed_drag_coefficients(cd_cabin=math.nan)
        with self.assertRaises(ValueError):
            bed_drag_coefficients(dynamic_pressure_pa=-1.0)


if __name__ == "__main__":
    unittest.main()
