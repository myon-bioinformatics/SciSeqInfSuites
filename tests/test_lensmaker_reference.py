"""Scientific acceptance of thin-lens maker closed forms."""

import math
import unittest

from ssislib.exam_science_catalog import thin_lens_optics
from ssislib.lensmaker_reference import lensmaker_focal_length, lensmaker_power


class LensmakerReferenceTests(unittest.TestCase):
    def test_biconvex_hand_identity(self):
        index, radius1, radius2 = 1.5, 0.2, -0.2
        power = lensmaker_power(index, radius1, radius2)
        expected_power = (index - 1.0) * (1.0 / radius1 - 1.0 / radius2)
        self.assertAlmostEqual(power, expected_power, places=15)
        self.assertAlmostEqual(lensmaker_focal_length(index, radius1, radius2), 1.0 / power, places=15)

    def test_biconvex_converges_and_biconcave_diverges(self):
        converging = lensmaker_focal_length(1.5, 0.1, -0.1)
        diverging = lensmaker_focal_length(1.5, -0.1, 0.1)
        self.assertGreater(converging, 0.0)
        self.assertLess(diverging, 0.0)
        self.assertAlmostEqual(converging, -diverging, places=15)

    def test_power_is_reciprocal_focal_length_and_planar_surface(self):
        focal = lensmaker_focal_length(1.6, 0.25, math.inf)
        power = lensmaker_power(1.6, 0.25, math.inf)
        self.assertAlmostEqual(power, 1.0 / focal, places=15)
        expected = 1.0 / ((1.6 - 1.0) * (1.0 / 0.25))
        self.assertAlmostEqual(focal, expected, places=15)
        image = thin_lens_optics(object_dist_m=0.8, focal_length_m=focal)
        self.assertGreater(image["image_dist_m"], 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            lensmaker_focal_length(1.0, 0.1, -0.1)
        with self.assertRaises(ValueError):
            lensmaker_focal_length(0.0, 0.1, -0.1)
        with self.assertRaises(ValueError):
            lensmaker_power(1.5, 0.0, -0.1)
        with self.assertRaises(ValueError):
            lensmaker_power(1.5, 0.1, 0.1)
        with self.assertRaises(ValueError):
            lensmaker_focal_length(True, 0.1, -0.1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lensmaker_power(1.5, float("nan"), -0.1)


if __name__ == "__main__":
    unittest.main()
