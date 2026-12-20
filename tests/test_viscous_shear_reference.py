"""Scientific acceptance of Newtonian shear closed forms."""

import unittest

from ssislib.viscous_shear_reference import newtonian_shear_stress


class ViscousShearReferenceTests(unittest.TestCase):
    def test_shear_stress_sign_and_scale(self):
        self.assertAlmostEqual(newtonian_shear_stress(0.5, 4.0), 2.0, places=15)
        self.assertAlmostEqual(newtonian_shear_stress(0.5, -4.0), -2.0, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            newtonian_shear_stress(0.0, 1.0)
        with self.assertRaises(ValueError):
            newtonian_shear_stress(1.0, float("nan"))


if __name__ == "__main__":
    unittest.main()
