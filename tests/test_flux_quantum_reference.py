"""Scientific acceptance of the flux-quantum closed form."""
import unittest

from ssislib.flux_quantum_reference import (
    flux_matches_printed_rounding,
    flux_quantum_facts,
    flux_quantum_wb,
    pinned_flux_wb,
)


class FluxQuantumReferenceTests(unittest.TestCase):
    def test_quantum_rounds_to_the_printed_label(self):
        self.assertTrue(flux_matches_printed_rounding())
        self.assertAlmostEqual(pinned_flux_wb(11), 11.0 * flux_quantum_wb(), places=20)

    def test_facts_keep_the_single_vortex_fraction_as_a_label(self):
        facts = flux_quantum_facts()
        self.assertFalse(facts["single_vortex_fraction_is_exact_quantum"])
        self.assertTrue(facts["single_vortex_fraction_varies"])
        self.assertEqual(facts["printed_vortex_count"], 11)
        self.assertEqual(facts["printed_vortex_counts"], (10, 11))
        self.assertTrue(facts["aoi_owns_identity_checks"])

    def test_rejects_nonpositive_vortex_count(self):
        with self.assertRaises(ValueError):
            pinned_flux_wb(0)


if __name__ == "__main__":
    unittest.main()
