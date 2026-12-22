"""Scientific acceptance of the hydrogen orbital closed forms."""
import math
import unittest

from ssislib.hydrogen_orbital_reference import (
    FIGURE_STATES,
    equatorial_blank,
    hydrogen_orbital_facts,
    hydrogen_wavefunction,
    radial_node_count,
    radial_probability,
    radial_wavefunction,
    real_spherical_harmonic,
)


def _radial_norm(n, l, *, a0=1.0, rmax=60.0, steps=12000):
    dr = rmax / steps
    total = 0.0
    previous = 0.0
    for i in range(steps + 1):
        radius = i * dr
        value = radial_probability(n, l, radius, a0=a0)
        if i:
            total += 0.5 * (previous + value) * dr
        previous = value
    return total


def _sign_changes(n, l):
    previous = radial_wavefunction(n, l, 1.0e-4)
    changes = 0
    for i in range(1, 8000):
        current = radial_wavefunction(n, l, i * 0.01)
        if current == 0.0:
            continue
        if previous * current < 0.0:
            changes += 1
        previous = current
    return changes


class HydrogenOrbitalReferenceTests(unittest.TestCase):
    def test_figure_lists_twenty_nonnegative_m_states(self):
        self.assertEqual(len(FIGURE_STATES), 20)
        self.assertEqual(len(set(FIGURE_STATES)), 20)
        self.assertTrue(all(m >= 0 for _, _, m in FIGURE_STATES))

    def test_radial_functions_are_normalized(self):
        for n, l, _ in ((1, 0, 0), (2, 0, 0), (2, 1, 0), (4, 1, 0), (4, 3, 0)):
            self.assertAlmostEqual(_radial_norm(n, l), 1.0, places=4)

    def test_radial_node_count_matches_sign_changes(self):
        for n, l in ((1, 0), (2, 0), (2, 1), (3, 1), (4, 0), (4, 1), (4, 3)):
            self.assertEqual(radial_node_count(n, l), n - l - 1)
            self.assertEqual(_sign_changes(n, l), n - l - 1)

    def test_real_spherical_harmonics_match_known_values(self):
        self.assertAlmostEqual(real_spherical_harmonic(0, 0, 0.3, 1.1), 0.5 / math.sqrt(math.pi), places=12)
        self.assertAlmostEqual(real_spherical_harmonic(1, 0, 0.0, 0.0), math.sqrt(3.0 / (4.0 * math.pi)), places=12)
        self.assertAlmostEqual(real_spherical_harmonic(1, 0, math.pi / 2, 0.0), 0.0, places=12)

    def test_equatorial_blank_follows_odd_l_minus_m(self):
        for n, l, m in FIGURE_STATES:
            blank = equatorial_blank(n, l, m)
            self.assertEqual(blank, (l - m) % 2 == 1)
            sample = hydrogen_wavefunction(n, l, m, 1.5, math.pi / 2, 0.4)
            if blank:
                self.assertAlmostEqual(sample, 0.0, places=12)
            elif l != 0:
                self.assertGreater(abs(sample), 0.0)

    def test_facts_leave_identity_checks_to_aoi(self):
        facts = hydrogen_orbital_facts()
        self.assertEqual(facts["figure_state_count"], 20)
        self.assertTrue(facts["aoi_owns_identity_checks"])
        self.assertTrue(facts["ssis_exposes_closed_form"])

    def test_rejects_invalid_quantum_numbers_and_radius(self):
        with self.assertRaises(ValueError):
            radial_wavefunction(2, 2, 1.0)
        with self.assertRaises(ValueError):
            hydrogen_wavefunction(2, 1, 2, 1.0, 0.2, 0.3)
        with self.assertRaises(ValueError):
            radial_wavefunction(1, 0, -0.1)
        with self.assertRaises(ValueError):
            radial_wavefunction(1, 0, 1.0, a0=0.0)


if __name__ == "__main__":
    unittest.main()
