"""Scientific acceptance of spherical-mirror Gaussian closed forms."""

import unittest

from ssislib.spherical_mirror_reference import (
    spherical_mirror_image,
    spherical_mirror_magnification,
)


class SphericalMirrorReferenceTests(unittest.TestCase):
    def test_concave_mirror_hand_identity(self):
        # do = 30 cm, f = 10 cm → di = 15 cm, m = -0.5.
        state = spherical_mirror_image(0.30, 0.10)
        self.assertAlmostEqual(state["image_distance_m"], 0.15, places=15)
        self.assertAlmostEqual(state["magnification"], -0.5, places=15)
        self.assertAlmostEqual(
            1.0 / 0.10,
            1.0 / 0.30 + 1.0 / state["image_distance_m"],
            places=12,
        )

    def test_real_is_positive_sign_convention(self):
        concave_real = spherical_mirror_image(0.30, 0.10)
        self.assertGreater(concave_real["image_distance_m"], 0.0)
        self.assertLess(concave_real["magnification"], 0.0)
        concave_virtual = spherical_mirror_image(0.05, 0.10)
        self.assertLess(concave_virtual["image_distance_m"], 0.0)
        self.assertGreater(concave_virtual["magnification"], 0.0)
        convex = spherical_mirror_image(0.20, -0.10)
        self.assertLess(convex["image_distance_m"], 0.0)
        self.assertGreater(convex["magnification"], 0.0)
        self.assertAlmostEqual(
            spherical_mirror_magnification(0.15, 0.30),
            -0.5,
            places=15,
        )

    def test_magnification_matches_image_formula(self):
        state = spherical_mirror_image(0.40, 0.12)
        self.assertAlmostEqual(
            state["magnification"],
            -state["image_distance_m"] / state["object_distance_m"],
            places=15,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            spherical_mirror_image(0.0, 0.10)
        with self.assertRaises(ValueError):
            spherical_mirror_image(-0.20, 0.10)
        with self.assertRaises(ValueError):
            spherical_mirror_image(0.10, 0.10)
        with self.assertRaises(ValueError):
            spherical_mirror_image(0.20, 0.0)
        with self.assertRaises(ValueError):
            spherical_mirror_image(True, 0.10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            spherical_mirror_image(float("nan"), 0.10)
        with self.assertRaises(ValueError):
            spherical_mirror_magnification(0.0, 0.20)
        with self.assertRaises(ValueError):
            spherical_mirror_magnification(0.10, 0.0)


if __name__ == "__main__":
    unittest.main()
