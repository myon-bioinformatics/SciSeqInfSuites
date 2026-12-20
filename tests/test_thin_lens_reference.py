"""Scientific acceptance of thin-lens imaging closed forms."""

import unittest

from ssislib.exam_science_catalog import thin_lens_optics
from ssislib.thin_lens_reference import thin_lens_image


class ThinLensReferenceTests(unittest.TestCase):
    def test_image_matches_exam_solver(self):
        image = thin_lens_image(0.3, 0.1)
        self.assertAlmostEqual(image["image_dist_m"], 0.15, places=12)
        self.assertAlmostEqual(image["magnification"], -0.5, places=12)
        self.assertEqual(image["is_real_image"], 1.0)
        self.assertEqual(thin_lens_optics(object_dist_m=0.3, focal_length_m=0.1), image)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            thin_lens_image(0.3, 0.0)
        with self.assertRaises(ValueError):
            thin_lens_image(0.1, 0.1)


if __name__ == "__main__":
    unittest.main()
