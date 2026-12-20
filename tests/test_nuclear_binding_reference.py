"""Scientific acceptance of nuclear mass-defect and binding-energy closed forms."""

import unittest

from ssislib.exam_science_common import C_LIGHT
from ssislib.nuclear_binding_reference import (
    binding_energy,
    binding_energy_per_nucleon,
    mass_defect,
    mass_energy,
)


class NuclearBindingReferenceTests(unittest.TestCase):
    def test_mass_defect_and_binding_hand_identity(self):
        # Caller-supplied illustration masses, not a shipped nuclide table.
        proton_mass = 1.67262192369e-27
        neutron_mass = 1.67492749804e-27
        nucleus_mass = 3.3435837724e-27
        defect = mass_defect(1, 1, proton_mass, neutron_mass, nucleus_mass)
        expected = proton_mass + neutron_mass - nucleus_mass
        self.assertAlmostEqual(defect, expected, delta=1e-40)
        energy = binding_energy(1, 1, proton_mass, neutron_mass, nucleus_mass)
        self.assertAlmostEqual(energy, defect * C_LIGHT * C_LIGHT, delta=1e-24)
        per_nucleon = binding_energy_per_nucleon(1, 1, proton_mass, neutron_mass, nucleus_mass)
        self.assertAlmostEqual(per_nucleon, energy / 2.0, delta=1e-24)

    def test_signed_defect_rule(self):
        bound = mass_defect(1, 0, 1.0, 1.0, 0.9)
        unbound = mass_defect(1, 0, 1.0, 1.0, 1.1)
        self.assertGreater(bound, 0.0)
        self.assertLess(unbound, 0.0)
        self.assertLess(binding_energy(1, 0, 1.0, 1.0, 1.1), 0.0)
        self.assertGreater(binding_energy(1, 0, 1.0, 1.0, 0.9), 0.0)

    def test_energy_matches_defect_times_c_squared(self):
        defect = mass_defect(2, 2, 1.67e-27, 1.67e-27, 6.64e-27)
        energy = binding_energy(2, 2, 1.67e-27, 1.67e-27, 6.64e-27)
        self.assertAlmostEqual(energy, defect * C_LIGHT ** 2, delta=1e-20)
        self.assertAlmostEqual(
            binding_energy_per_nucleon(2, 2, 1.67e-27, 1.67e-27, 6.64e-27),
            energy / 4.0,
            delta=1e-20,
        )

    def test_mass_energy_matches_c_squared(self):
        mass = 1.0e-3
        self.assertAlmostEqual(mass_energy(mass), mass * C_LIGHT * C_LIGHT, delta=1e-6)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            mass_defect(0, 0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            mass_defect(-1, 1, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            mass_defect(True, 1, 1.0, 1.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mass_defect(1, 1, 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            mass_defect(1, 1, 1.0, 1.0, float("nan"))
        with self.assertRaises(ValueError):
            binding_energy_per_nucleon(0, 0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            binding_energy(1.0, 1, 1.0, 1.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mass_energy(0.0)


if __name__ == "__main__":
    unittest.main()
