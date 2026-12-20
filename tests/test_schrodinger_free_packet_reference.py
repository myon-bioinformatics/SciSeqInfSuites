"""Scientific acceptance of the ħ = m = 1 free Schrödinger Gaussian packet."""

import math
import unittest

from ssislib.calculus import integrate_simpson
from ssislib.exam_science_common import H_PLANCK
from ssislib.exam_science_wave_induced_loop_jeans import gaussian_wavepacket_spread
from ssislib.klein_gordon_reference import dispersion_omega
from ssislib.schrodinger_free_packet_reference import (
    VIDEO_SIGMA_END_LABEL,
    VIDEO_SIGMA_START_LABEL,
    free_gaussian_packet,
    free_gaussian_packet_norm,
    free_gaussian_packet_width,
    free_packet_spreading_time,
    printed_sigma_formula,
    schrodinger_packet_display_facts,
)


class SchrodingerFreePacketReferenceTests(unittest.TestCase):
    def test_printed_sigma_matches_hbar_m_1_width(self):
        sigma0 = VIDEO_SIGMA_START_LABEL
        self.assertAlmostEqual(free_packet_spreading_time(sigma0), 2.0 * sigma0 * sigma0)
        at_start = free_gaussian_packet_width(0.0, sigma0=sigma0)
        self.assertAlmostEqual(float(at_start["sigma"]), sigma0, places=15)
        self.assertTrue(at_start["printed_formula_matches_hbar_m_1"])
        later = 1.25
        width = free_gaussian_packet_width(later, sigma0=sigma0)
        self.assertAlmostEqual(
            float(width["sigma"]), printed_sigma_formula(later, sigma0), places=15
        )
        # SI exam width agrees after mapping mass to ħ_SI so ħ/m = 1 numerically.
        hbar_si = H_PLANCK / (2.0 * math.pi)
        exam = gaussian_wavepacket_spread(
            later, initial_width_m=sigma0, mass_kg=hbar_si
        )
        self.assertAlmostEqual(float(exam["position_width_m"]), float(width["sigma"]), places=12)

    def test_packet_is_normalized_and_matches_density(self):
        packet = free_gaussian_packet(0.0, 0.0, sigma0=0.8)
        self.assertAlmostEqual(packet["im"], 0.0, places=15)
        self.assertAlmostEqual(packet["rho"], packet["re"] ** 2 + packet["im"] ** 2, places=15)
        self.assertEqual(packet["height"], packet["re"])
        self.assertEqual(packet["depth"], packet["im"])
        self.assertEqual(packet["length"], 0.0)
        norm = free_gaussian_packet_norm(0.0, sigma0=0.8)
        self.assertAlmostEqual(norm["integral"], 1.0, places=8)
        later = free_gaussian_packet_norm(1.5, sigma0=0.8)
        self.assertAlmostEqual(later["integral"], 1.0, places=8)
        reused = integrate_simpson(
            lambda x: free_gaussian_packet(x, 1.5, sigma0=0.8)["rho"],
            -40.0,
            40.0,
            steps=4000,
        )
        self.assertAlmostEqual(later["integral"], reused, places=15)

    def test_phase_rotates_and_density_spreads(self):
        start = free_gaussian_packet(0.0, 0.0, sigma0=0.8)
        later = free_gaussian_packet(0.0, 1.2, sigma0=0.8)
        self.assertNotAlmostEqual(later["im"], start["im"], places=6)
        self.assertLess(later["rho"], start["rho"])
        width = free_gaussian_packet_width(1.2, sigma0=0.8)
        self.assertGreater(float(width["sigma"]), 0.8)

    def test_display_labels_are_not_fitted_ticks(self):
        facts = schrodinger_packet_display_facts()
        self.assertEqual(facts["sigma_start_label"], 0.80)
        self.assertEqual(facts["sigma_end_label"], 1.38)
        self.assertEqual(VIDEO_SIGMA_START_LABEL, 0.80)
        self.assertEqual(VIDEO_SIGMA_END_LABEL, 1.38)
        self.assertFalse(facts["sigma_labels_are_fitted_simulation"])
        self.assertFalse(facts["every_intermediate_sigma_tick_independently_read"])
        self.assertFalse(facts["polyrhythm_is_physics_input"])
        self.assertFalse(facts["audio_engine_added"])
        self.assertTrue(facts["printed_formula_matches_hbar_m_1"])
        # Klein-Gordon remains a different dispersion; do not treat it as Schrödinger.
        self.assertNotAlmostEqual(dispersion_omega(1.0, mass=1.0, c=1.0, hbar=1.0), 0.5)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            free_gaussian_packet_width(0.0, sigma0=0.0)
        with self.assertRaises(ValueError):
            free_gaussian_packet(math.nan, 0.0)
        with self.assertRaises(ValueError):
            free_gaussian_packet_norm(0.0, steps=3)
        with self.assertRaises(ValueError):
            printed_sigma_formula(0.0, sigma0=-1.0)


if __name__ == "__main__":
    unittest.main()
