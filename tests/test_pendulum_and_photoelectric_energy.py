"""Scientific acceptance of pendulum and photoelectric joule closed forms."""

import math, unittest

from ssislib.exam_science_common import E_CHARGE
from ssislib.nonlinear_pendulum_reference import (
    nonlinear_pendulum_period,
    pendulum_potential_energy,
)
from ssislib.photoelectric_effect_reference import (
    photoelectric_max_kinetic_energy,
    photoelectric_stopping_potential,
)


class PendulumAndPhotoelectricEnergyTests(unittest.TestCase):
    def test_pendulum_bottom_and_exam_energy(self):
        self.assertEqual(pendulum_potential_energy(1.0, 1.0, 0.0), 0.0)
        upright = pendulum_potential_energy(2.0, 0.5, math.pi, gravity_mps2=10.0)
        self.assertAlmostEqual(upright, 20.0, places=12)
        exam = nonlinear_pendulum_period(theta0_rad=1.2)
        self.assertEqual(
            exam["initial_energy_j"],
            pendulum_potential_energy(1.0, 1.0, 1.2),
        )

    def test_photoelectric_threshold_and_joule_form(self):
        self.assertEqual(photoelectric_max_kinetic_energy(2.0e-19, 3.0e-19), 0.0)
        self.assertAlmostEqual(
            photoelectric_max_kinetic_energy(5.0e-19, 3.0e-19),
            2.0e-19,
            places=30,
        )
        stopping = photoelectric_stopping_potential(wavelength_nm=250.0, work_function_ev=2.3)
        self.assertAlmostEqual(
            stopping["max_ke_j"],
            stopping["max_ke_ev"] * E_CHARGE,
            delta=1e-30,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            pendulum_potential_energy(0.0, 1.0, 0.2)
        with self.assertRaises(ValueError):
            photoelectric_max_kinetic_energy(0.0, 1.0e-19)
        with self.assertRaises(ValueError):
            photoelectric_max_kinetic_energy(1.0e-19, -1.0e-19)


if __name__ == "__main__":
    unittest.main()
