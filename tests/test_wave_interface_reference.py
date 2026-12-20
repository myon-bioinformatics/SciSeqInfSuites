"""Scientific acceptance of the normal-incidence interface closed form."""

import unittest

from ssislib.wave_interface_reference import (
    characteristic_impedance,
    normal_incidence_interface,
    wave_interface_facts,
)


class WaveInterfaceReferenceTests(unittest.TestCase):
    def test_characteristic_impedance_is_density_times_speed(self):
        self.assertAlmostEqual(characteristic_impedance(1.204, 343.0), 1.204 * 343.0, places=12)

    def test_equal_impedances_transmit_all_intensity(self):
        row = normal_incidence_interface(400.0, 400.0)
        self.assertAlmostEqual(row["pressure_reflection"], 0.0, places=15)
        self.assertAlmostEqual(row["pressure_transmission"], 1.0, places=15)
        self.assertAlmostEqual(row["intensity_transmission"], 1.0, places=15)

    def test_intensity_coefficients_sum_to_one_and_ignore_swap(self):
        row = normal_incidence_interface(413.0, 1.48e6)
        swapped = normal_incidence_interface(1.48e6, 413.0)
        self.assertAlmostEqual(
            row["intensity_reflection"] + row["intensity_transmission"], 1.0, places=12
        )
        self.assertAlmostEqual(
            row["pressure_transmission"], 1.0 + row["pressure_reflection"], places=12
        )
        self.assertAlmostEqual(
            row["intensity_transmission"], swapped["intensity_transmission"], places=12
        )
        self.assertLess(row["intensity_transmission"], 0.002)
        self.assertGreater(row["intensity_transmission"], 0.001)

    def test_facts_leave_identity_checks_to_aoi(self):
        facts = wave_interface_facts()
        self.assertTrue(facts["aoi_owns_identity_checks"])
        self.assertTrue(facts["ssis_exposes_closed_form"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            characteristic_impedance(0.0, 343.0)
        with self.assertRaises(ValueError):
            normal_incidence_interface(-1.0, 2.0)
        with self.assertRaises(ValueError):
            normal_incidence_interface(1.0, float("nan"))
