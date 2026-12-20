"""Scientific acceptance of uniform charged-sphere closed forms."""

import unittest

from ssislib.charged_sphere_reference import uniform_sphere_electrostatics
from ssislib.coulomb_point_charge_reference import point_charge_electric_field, point_charge_potential
from ssislib.exam_science_catalog import solve_exam_reference


class ChargedSphereReferenceTests(unittest.TestCase):
    def test_outside_matches_point_charge_and_exam(self):
        charge, radius, radial = 1.0e-6, 0.1, 0.2
        state = uniform_sphere_electrostatics(charge, radius, radial)
        self.assertAlmostEqual(state["electric_field_v_m"], point_charge_electric_field(charge, radial), places=6)
        self.assertAlmostEqual(state["potential_v"], point_charge_potential(charge, radial), places=6)
        exam = solve_exam_reference(
            "gauss_charged_sphere",
            total_charge_c=charge,
            sphere_radius_m=radius,
            radial_r_m=radial,
        )
        self.assertEqual(exam["electric_field_v_m"], state["electric_field_v_m"])
        self.assertEqual(exam["potential_v"], state["potential_v"])
        self.assertEqual(exam["self_energy_j"], state["self_energy_j"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            uniform_sphere_electrostatics(1.0e-6, 0.0, 0.05)
        with self.assertRaises(ValueError):
            uniform_sphere_electrostatics(1.0e-6, 0.1, -0.01)


if __name__ == "__main__":
    unittest.main()
