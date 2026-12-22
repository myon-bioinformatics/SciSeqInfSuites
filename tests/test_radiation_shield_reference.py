"""Scientific acceptance of the educational radiation-shield closed forms."""
import math
import unittest

from ssislib.radiation_shield_reference import (
    LEAD_HALF_VALUE_CM,
    PRINTED_LEAD_TRANSMISSION,
    alpha_daughter,
    gamma_half_value_layer,
    gamma_transmission,
    neutron_mean_energy_after_scatter,
    radiation_shield_facts,
)


class RadiationShieldReferenceTests(unittest.TestCase):
    def test_alpha_decay_drops_mass_by_four_and_charge_by_two(self):
        daughter = alpha_daughter(241, 95)
        self.assertEqual(daughter["mass_number"], 237)
        self.assertEqual(daughter["atomic_number"], 93)
        self.assertEqual(daughter["alpha_mass_number"], 4)
        self.assertEqual(daughter["alpha_atomic_number"], 2)

    def test_gamma_transmission_is_exponential(self):
        mu = math.log(2.0) / LEAD_HALF_VALUE_CM
        self.assertAlmostEqual(gamma_half_value_layer(mu), 1.0, places=12)
        self.assertAlmostEqual(gamma_transmission(1.0, mu, 1.0), 0.5, places=12)
        self.assertAlmostEqual(gamma_transmission(1.0, mu, 5.0), 0.03125, places=12)
        self.assertAlmostEqual(gamma_transmission(1.0, mu, 0.0), 1.0, places=12)

    def test_printed_lead_label_stays_beside_five_half_layers(self):
        self.assertEqual(PRINTED_LEAD_TRANSMISSION, 0.033)
        self.assertAlmostEqual(2.0 ** -5, 0.03125, places=12)
        self.assertNotEqual(PRINTED_LEAD_TRANSMISSION, 0.03125)

    def test_hydrogen_scatter_leaves_half_the_mean_energy(self):
        self.assertAlmostEqual(neutron_mean_energy_after_scatter(8.0, 1), 4.0, places=12)
        heavy = neutron_mean_energy_after_scatter(8.0, 207)
        self.assertGreater(heavy, 7.9)
        self.assertLess(heavy, 8.0)

    def test_facts_leave_identity_checks_to_aoi(self):
        facts = radiation_shield_facts()
        self.assertTrue(facts["aoi_owns_identity_checks"])
        self.assertTrue(facts["hydrogen_scatter_leaves_half"])
        self.assertFalse(facts["reactor_model"])

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            alpha_daughter(3, 2)
        with self.assertRaises(ValueError):
            gamma_transmission(1.0, -0.1, 1.0)
        with self.assertRaises(ValueError):
            gamma_half_value_layer(0.0)
        with self.assertRaises(ValueError):
            neutron_mean_energy_after_scatter(1.0, 0)
        with self.assertRaises(ValueError):
            neutron_mean_energy_after_scatter(-1.0, 1)


if __name__ == "__main__":
    unittest.main()
