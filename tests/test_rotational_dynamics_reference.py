"""Scientific acceptance of rotational-dynamics closed forms."""

import math
import unittest

from ssislib.rotational_dynamics_reference import (
    angular_acceleration,
    angular_momentum,
    moment_of_inertia_hoop,
    moment_of_inertia_point_mass,
    moment_of_inertia_solid_cylinder,
    moment_of_inertia_solid_sphere,
    moment_of_inertia_thin_rod_center,
    rotational_kinetic_energy,
    rotational_work,
    torque_from_force,
)


class RotationalDynamicsReferenceTests(unittest.TestCase):
    def test_torque_inertia_and_rotor_identities(self):
        self.assertAlmostEqual(torque_from_force(2.0, 5.0, math.pi / 2.0), 10.0, places=12)
        self.assertAlmostEqual(moment_of_inertia_point_mass(2.0, 3.0), 18.0, places=15)
        self.assertAlmostEqual(moment_of_inertia_thin_rod_center(12.0, 2.0), 4.0, places=15)
        self.assertAlmostEqual(moment_of_inertia_solid_cylinder(4.0, 1.0), 2.0, places=15)
        self.assertAlmostEqual(moment_of_inertia_solid_sphere(5.0, 1.0), 2.0, places=15)
        self.assertAlmostEqual(moment_of_inertia_hoop(3.0, 2.0), 12.0, places=15)
        self.assertAlmostEqual(angular_acceleration(10.0, 2.0), 5.0, places=15)
        self.assertAlmostEqual(angular_momentum(2.0, 3.0), 6.0, places=15)
        self.assertAlmostEqual(rotational_kinetic_energy(2.0, 3.0), 9.0, places=15)
        self.assertAlmostEqual(rotational_work(4.0, 0.5), 2.0, places=15)
        self.assertAlmostEqual(rotational_work(-4.0, 0.5), -2.0, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            torque_from_force(-1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            angular_acceleration(1.0, 0.0)
        with self.assertRaises(ValueError):
            moment_of_inertia_solid_sphere(1.0, 0.0)
        with self.assertRaises(ValueError):
            rotational_work(1.0, float("inf"))


if __name__ == "__main__":
    unittest.main()
