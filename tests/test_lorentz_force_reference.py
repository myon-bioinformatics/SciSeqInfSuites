"""Scientific acceptance of Lorentz-force closed forms."""

import unittest

from ssislib.lorentz_force_reference import (
    lorentz_force,
    lorentz_magnetic_force,
    magnetic_force_dot_velocity,
)


class LorentzForceReferenceTests(unittest.TestCase):
    def test_cross_product_hand_identity(self):
        force = lorentz_force(
            2.0,
            (3.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 4.0),
        )
        self.assertAlmostEqual(force[0], 0.0, places=15)
        self.assertAlmostEqual(force[1], -24.0, places=15)
        self.assertAlmostEqual(force[2], 0.0, places=15)

    def test_charge_and_cross_product_signs(self):
        positive = lorentz_magnetic_force(1.0, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        negative = lorentz_magnetic_force(-1.0, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        self.assertLess(positive[1], 0.0)
        self.assertGreater(negative[1], 0.0)
        electric = lorentz_force(1.5, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertGreater(electric[0], 0.0)
        reversed_charge = lorentz_force(-1.5, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self.assertLess(reversed_charge[0], 0.0)

    def test_magnetic_force_is_perpendicular_to_velocity(self):
        charge = -1.6e-19
        velocity = (2.0e5, -1.0e5, 3.0e4)
        magnetic = (0.2, -0.4, 0.1)
        electric = (10.0, 0.0, -5.0)
        power = magnetic_force_dot_velocity(charge, velocity, magnetic)
        self.assertAlmostEqual(power, 0.0, places=18)
        total = lorentz_force(charge, velocity, electric, magnetic)
        magnetic_only = lorentz_magnetic_force(charge, velocity, magnetic)
        electric_only = lorentz_force(charge, velocity, electric, (0.0, 0.0, 0.0))
        for index in range(3):
            self.assertAlmostEqual(
                total[index],
                electric_only[index] + magnetic_only[index],
                places=18,
            )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            lorentz_force(1.0, (1.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            lorentz_magnetic_force(1.0, (1.0, 0.0, 0.0), (0.0, 0.0))
        with self.assertRaises(ValueError):
            lorentz_force(True, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lorentz_force(1.0, (float("nan"), 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            magnetic_force_dot_velocity(1.0, (1.0, 0.0, 0.0), (0.0, float("inf"), 0.0))


if __name__ == "__main__":
    unittest.main()
