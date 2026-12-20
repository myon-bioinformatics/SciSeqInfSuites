"""Scientific acceptance of nuclear-reaction Q-value closed forms."""

import unittest

from ssislib.exam_science_common import C_LIGHT
from ssislib.nuclear_reaction_reference import reaction_mass_change, reaction_q_value


class NuclearReactionReferenceTests(unittest.TestCase):
    def test_q_value_hand_identity(self):
        # Caller-supplied illustration masses, not a shipped reaction table.
        initial = (1.007825, 2.014102)
        final = (3.016029, 1.008665)
        # Scale the illustration numbers into kilograms without claiming a table.
        scale = 1.660539e-27
        initial_kg = tuple(mass * scale for mass in initial)
        final_kg = tuple(mass * scale for mass in final)
        mass_change = reaction_mass_change(initial_kg, final_kg)
        expected = sum(initial_kg) - sum(final_kg)
        self.assertAlmostEqual(mass_change, expected, delta=1e-40)
        energy = reaction_q_value(initial_kg, final_kg)
        self.assertAlmostEqual(energy, mass_change * C_LIGHT * C_LIGHT, delta=1e-20)

    def test_exoergic_and_endoergic_signs(self):
        exoergic = reaction_q_value((2.0, 2.0), (3.9,))
        endoergic = reaction_q_value((2.0,), (1.1, 1.0))
        self.assertGreater(exoergic, 0.0)
        self.assertLess(endoergic, 0.0)
        self.assertGreater(reaction_mass_change((2.0, 2.0), (3.9,)), 0.0)
        self.assertLess(reaction_mass_change((2.0,), (1.1, 1.0)), 0.0)

    def test_q_equals_mass_change_times_c_squared(self):
        initial = (5.0e-27, 1.0e-27)
        final = (5.8e-27,)
        mass_change = reaction_mass_change(initial, final)
        energy = reaction_q_value(initial, final)
        self.assertAlmostEqual(energy, mass_change * C_LIGHT ** 2, delta=1e-18)
        self.assertAlmostEqual(reaction_q_value((1.0,), (1.0,)), 0.0, delta=1e-30)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            reaction_q_value((), (1.0,))
        with self.assertRaises(ValueError):
            reaction_q_value((1.0,), ())
        with self.assertRaises(ValueError):
            reaction_mass_change((0.0,), (1.0,))
        with self.assertRaises(ValueError):
            reaction_q_value((1.0, -0.2), (0.7,))
        with self.assertRaises(ValueError):
            reaction_q_value((True,), (1.0,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            reaction_mass_change((float("nan"),), (1.0,))


if __name__ == "__main__":
    unittest.main()
