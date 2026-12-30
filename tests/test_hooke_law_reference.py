"""Scientific acceptance of Hooke's-law closed forms."""

import unittest

from ssislib.hooke_law_reference import hooke_elastic_energy, hooke_force


class HookeLawReferenceTests(unittest.TestCase):
    def test_force_and_energy_hand_identity(self):
        stiffness, displacement = 200.0, 0.05
        self.assertAlmostEqual(hooke_force(stiffness, displacement), -10.0, places=15)
        self.assertAlmostEqual(hooke_elastic_energy(stiffness, displacement), 0.25, places=15)

    def test_explicit_unit_keywords(self):
        for function, expected in ((hooke_force, -2.0), (hooke_elastic_energy, 0.1)):
            self.assertAlmostEqual(function(stiffness_newtons_per_meter=20, displacement_meters=0.1),
                                   expected)
            with self.assertRaises(TypeError):
                function(spring_k=20, displacement_m=0.1)

    def test_restoring_force_sign_and_energy_evenness(self):
        self.assertLess(hooke_force(50.0, 0.1), 0.0)
        self.assertGreater(hooke_force(50.0, -0.1), 0.0)
        self.assertAlmostEqual(hooke_force(50.0, 0.0), 0.0, places=15)
        self.assertGreaterEqual(hooke_elastic_energy(50.0, 0.1), 0.0)
        self.assertAlmostEqual(
            hooke_elastic_energy(50.0, 0.1),
            hooke_elastic_energy(50.0, -0.1),
            places=15,
        )

    def test_energy_matches_half_force_displacement_magnitude(self):
        stiffness, displacement = 80.0, -0.25
        force = hooke_force(stiffness, displacement)
        energy = hooke_elastic_energy(stiffness, displacement)
        self.assertAlmostEqual(energy, -0.5 * force * displacement, places=15)
        self.assertAlmostEqual(force, -stiffness * displacement, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            hooke_force(0.0, 0.1)
        with self.assertRaises(ValueError):
            hooke_force(-10.0, 0.1)
        with self.assertRaises(ValueError):
            hooke_elastic_energy(10.0, float("inf"))
        with self.assertRaises(ValueError):
            hooke_force(True, 0.1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            hooke_elastic_energy(10.0, float("nan"))


if __name__ == "__main__":
    unittest.main()
