"""Scientific acceptance of Coulomb friction closed forms."""

import unittest

from ssislib.friction_reference import kinetic_friction_force, static_friction_limit


class FrictionReferenceTests(unittest.TestCase):
    def test_friction_scales_with_normal_force(self):
        self.assertAlmostEqual(kinetic_friction_force(0.2, 10.0), 2.0, places=15)
        self.assertAlmostEqual(static_friction_limit(0.5, 10.0), 5.0, places=15)
        self.assertAlmostEqual(kinetic_friction_force(0.3, 0.0), 0.0, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            kinetic_friction_force(-0.1, 1.0)
        with self.assertRaises(ValueError):
            static_friction_limit(0.2, -1.0)
        with self.assertRaises(ValueError):
            kinetic_friction_force(True, 1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
