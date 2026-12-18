"""Scientific acceptance of molarity↔molality density conversions."""

import unittest

from ssislib.concentration_density_reference import (
    dilute_molality_approx,
    molality_from_molarity,
    molarity_from_molality,
)


class ConcentrationDensityReferenceTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        forward = molality_from_molarity(
            molarity_mol_per_m3=100.0,
            solution_density_kg_m3=1005.0,
            solute_molar_mass_kg_mol=0.05844,
        )
        back = molarity_from_molality(
            molality_mol_kg=forward["molality_mol_kg"],
            solution_density_kg_m3=1005.0,
            solute_molar_mass_kg_mol=0.05844,
        )
        self.assertAlmostEqual(back["molarity_mol_per_m3"], 100.0, places=10)

    def test_dilute_approx(self) -> None:
        res = dilute_molality_approx(
            molarity_mol_per_m3=100.0, solvent_density_kg_m3=1000.0
        )
        self.assertAlmostEqual(res["molality_mol_kg"], 0.1, places=15)

    def test_invalid_domains(self) -> None:
        with self.assertRaises(ValueError):
            molality_from_molarity(
                molarity_mol_per_m3=20000.0,
                solution_density_kg_m3=1000.0,
                solute_molar_mass_kg_mol=0.1,
            )
        with self.assertRaises(ValueError):
            dilute_molality_approx(solvent_density_kg_m3=0.0)


if __name__ == "__main__":
    unittest.main()
