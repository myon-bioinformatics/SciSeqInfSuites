"""Shared electrochemistry cases: batteries, electrolysis and half reactions."""
import math, unittest
from decimal import Decimal

from ssislib import electrochemistry as ec, load_vendored
from ssislib.nernst_cell_reference import nernst_concentration_cell, electrochemical_gibbs_energy

_conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
_xprobe = load_vendored("ssis_xprobe", "vendor/xprobe.py")


def species(elements, charge=0):
    return {"elements": elements, "charge_number": charge}


SPECIES = {
    "e-": species({}, -1), "Zn": species({"Zn": 1}), "Zn2+": species({"Zn": 1}, 2),
    "Cu": species({"Cu": 1}), "Cu2+": species({"Cu": 1}, 2),
    "Li+": species({"Li": 1}, 1), "CoO2": species({"Co": 1, "O": 2}),
    "LiCoO2": species({"Li": 1, "Co": 1, "O": 2}),
    "H2O": species({"H": 2, "O": 1}), "H2": species({"H": 2}), "O2": species({"O": 2}),
    "H+": species({"H": 1}, 1), "Pb": species({"Pb": 1}),
    "PbO2": species({"Pb": 1, "O": 2}), "H2SO4": species({"H": 2, "S": 1, "O": 4}),
    "PbSO4": species({"Pb": 1, "S": 1, "O": 4}),
    "Fe2+": species({"Fe": 1}, 2), "Fe3+": species({"Fe": 1}, 3),
}


def balance(coefficients):
    return ec.reaction_balance(coefficients, {name: SPECIES[name] for name in coefficients})


class ElectrochemistryTests(unittest.TestCase):
    def test_si_faraday_and_nernst_from_independent_defining_constants(self):
        exact_f = Decimal("1.602176634e-19") * Decimal("6.02214076e23")
        exact_r = Decimal("1.380649e-23") * Decimal("6.02214076e23")
        self.assertEqual(ec.FARADAY_C_PER_MOL, float(exact_f))
        self.assertEqual(ec.GAS_CONSTANT_J_PER_MOL_K, float(exact_r))
        self.assertEqual(ec.charge_from_extent(1.0, 1)["charge_c"], float(exact_f))
        self.assertEqual(electrochemical_gibbs_energy(1, 1.0), -float(exact_f))
        self.assertEqual(ec.faraday_from_charge(float(exact_f), 1)["electrons_mol"], 1.0)
        # Reversing concentrations reverses the voltage; equal concentrations
        # remain exactly zero. Decimal ln is independent of math.log.
        for anode, cathode in (("0.01", "1"), ("1", "0.01"), ("1", "1")):
            with self.subTest(anode=anode, cathode=cathode):
                exact_v = exact_r * Decimal("298.15") / (2 * exact_f) * (Decimal(cathode) / Decimal(anode)).ln()
                result = nernst_concentration_cell(c_anode_m=float(anode), c_cathode_m=float(cathode))
                expected = float(exact_v)
                self.assertLessEqual(abs(result["e_cell_v"] - expected), 3 * math.ulp(expected))
                self.assertAlmostEqual(result["delta_g_j_per_mol"], float(-2 * exact_f * exact_v), places=10)

    def test_half_and_full_reaction_balance(self):
        reactions = {
            "zinc_oxidation": {"Zn": -1, "Zn2+": 1, "e-": 2},
            "copper_reduction": {"Cu2+": -1, "e-": -2, "Cu": 1},
            "daniell": {"Zn": -1, "Cu2+": -1, "Zn2+": 1, "Cu": 1},
            "lithium_insertion": {"Li+": -1, "e-": -1, "CoO2": -1, "LiCoO2": 1},
            "lead_acid": {"Pb": -1, "PbO2": -1, "H2SO4": -2, "PbSO4": 2, "H2O": 2},
            "water_electrolysis": {"H2O": -2, "H2": 2, "O2": 1},
            "oxygen_evolution": {"H2O": -2, "O2": 1, "H+": 4, "e-": 4},
            "iron_redox": {"Fe2+": -1, "Fe3+": 1, "e-": 1},
        }
        conditions = {"balanced": {"col": "balanced", "op": "==", "value": True},
                      "charge": {"col": "charge_residual", "op": "==", "value": 0}}
        for name, reaction in reactions.items():
            with self.subTest(name=name):
                result = balance(reaction)
                self.assertTrue(all(v is True for v in _conditions.compare_conditions(result, conditions).values()))
                self.assertTrue(all(v == 0 for v in result["element_residuals"].values()))

    def test_capacity_different_electron_and_reactant_coefficients(self):
        for n, amounts, coefficients, extent in (
                (1, {"Li+": 3, "CoO2": 2}, {"Li+": 1, "CoO2": 1}, 2),
                (2, {"Zn": 3, "Cu2+": 1}, {"Zn": 1, "Cu2+": 1}, 1),
                (2, {"Pb": 5, "PbO2": 4, "H2SO4": 3}, {"Pb": 1, "PbO2": 1, "H2SO4": 2}, 1.5),
                (4, {"H2O": 3}, {"H2O": 2}, 1.5),
                (2, {"Zn": 0, "Cu2+": 3}, {"Zn": 1, "Cu2+": 1}, 0)):
            with self.subTest(n=n, amounts=amounts):
                result = ec.reaction_capacity(amounts, coefficients, n)
                self.assertEqual(result, ec.charge_from_extent(extent, n))
                self.assertAlmostEqual(result["charge_c"], extent * n * ec.FARADAY_C_PER_MOL)
                inverse = ec.faraday_from_charge(result["charge_c"], n)
                self.assertAlmostEqual(inverse["reaction_mol"], extent)
                self.assertAlmostEqual(inverse["electrons_mol"], n * extent)
                self.assertEqual(inverse, ec.faraday_stoichiometry(result["charge_c"], 1, n))

    def test_nernst_gibbs_and_ionic_properties(self):
        self.assertEqual(ec.log_reaction_quotient({"a": 1., "b": 1.}, {"a": -1, "b": 2}), 0)
        log_q = ec.log_reaction_quotient({"a": 0.1, "b": 0.1}, {"a": -1, "b": 2})
        self.assertAlmostEqual(log_q, math.log(0.1))
        self.assertEqual(ec.nernst_emf(1., 2, 0.), 1.)
        self.assertGreater(ec.nernst_emf(1., 2, log_q), 1.)
        self.assertLess(ec.nernst_emf(1., 2, -log_q), 1.)
        self.assertAlmostEqual(ec.nernst_emf(-1., 2, -log_q), -ec.nernst_emf(1., 2, log_q))
        self.assertTrue(math.isfinite(ec.log_reaction_quotient(
            {"a": 1e-300, "b": 1e300}, {"a": -1, "b": 2})))
        self.assertAlmostEqual(ec.gibbs_energy_j_per_mol(1., 2), -2 * ec.FARADAY_C_PER_MOL)
        self.assertGreater(ec.gibbs_energy_j_per_mol(-1., 2), 0)
        self.assertEqual(ec.ionic_charge_c(1., -1), -ec.FARADAY_C_PER_MOL)
        self.assertEqual(ec.ionic_charge_c(1., 2) + ec.ionic_charge_c(2., -1), 0.)
        self.assertEqual(ec.ionic_strength_molar({"Ca2+": 0.5, "Cl-": 1.}, {"Ca2+": 2, "Cl-": -1}), 1.5)

    def test_reaction_mutations_and_invalid_inputs(self):
        valid = {"Zn": -1, "Zn2+": 1, "e-": 2}
        cases = [
            {"name": "valid", "value": valid, "expected": True},
            {"name": "charge_error", "value": dict(valid, **{"e-": 1}), "expected": False},
            {"name": "element_error", "value": dict(valid, Zn=-2), "expected": False},
            {"name": "no_electrons", "value": {"Zn": -1, "Zn2+": 1}, "expected": False},
            {"name": "fraction", "value": dict(valid, Zn=-0.5), "raises": ValueError},
            {"name": "boolean", "value": dict(valid, Zn=True), "raises": ValueError},
        ]
        result = _xprobe.run_cases(lambda coefficients: balance(coefficients)["balanced"], cases)
        self.assertTrue(result["passed"], result)
        for bad in (True, 0, -1, 1.5, float("nan"), "2"):
            with self.subTest(n=bad), self.assertRaises(ValueError):
                ec.faraday_from_charge(1., bad)
        for call in (
                lambda: ec.reaction_capacity({"a": 1.}, {"b": 1}, 2),
                lambda: ec.reaction_capacity({"a": 1.}, {"a": 0}, 2),
                lambda: ec.faraday_from_charge(-1., 2),
                lambda: ec.faraday_stoichiometry(1e308, 1e308, 2),
                lambda: ec.charge_from_extent(1e308, 2),
                lambda: ec.log_reaction_quotient({"a": 0.}, {"a": 1}),
                lambda: ec.log_reaction_quotient({"a": 1.}, {"a": 0}),
                lambda: ec.nernst_emf(1., 2, 0., temperature_k=0.),
                lambda: ec.ionic_charge_c(1., 0.5),
                lambda: ec.ionic_strength_molar({"a": -1.}, {"a": 1}),
                lambda: ec.reaction_balance({"a": -1, "b": 1}, {"a": species({"H": 1})}),
                lambda: ec.reaction_balance({"a": -1, "b": 1}, {"a": species({}), "b": species({"H": 1})}),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
