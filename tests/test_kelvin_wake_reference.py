"""Scientific acceptance of the Kelvin wake closed forms."""
import math
import unittest

from ssislib.kelvin_wake_reference import (
    PRINTED_GRAVITY_MPS2,
    deep_water_transverse_wavelength,
    kelvin_wake_facts,
    kelvin_wake_half_angle,
)


class KelvinWakeReferenceTests(unittest.TestCase):
    def test_wavelength_is_two_pi_speed_squared_over_gravity(self):
        self.assertAlmostEqual(
            deep_water_transverse_wavelength(8.0, gravity_mps2=9.81),
            2.0 * math.pi * 64.0 / 9.81,
            places=12,
        )

    def test_doubling_speed_quadruples_wavelength(self):
        slow = deep_water_transverse_wavelength(4.0)
        fast = deep_water_transverse_wavelength(8.0)
        self.assertAlmostEqual(fast, 4.0 * slow, places=12)

    def test_printed_table_matches_gravity_9_81(self):
        printed = {
            6.0: 23.1,
            8.0: 41.0,
            10.0: 64.0,
        }
        for speed, shown in printed.items():
            wavelength = deep_water_transverse_wavelength(speed, gravity_mps2=PRINTED_GRAVITY_MPS2)
            self.assertEqual(round(wavelength, 1), shown)

    def test_half_angle_is_arcsin_one_third(self):
        angle = kelvin_wake_half_angle()
        self.assertAlmostEqual(math.sin(angle), 1.0 / 3.0, places=15)
        self.assertAlmostEqual(math.degrees(angle), 19.47122063449069, places=12)

    def test_facts_leave_identity_checks_to_aoi(self):
        facts = kelvin_wake_facts()
        self.assertTrue(facts["aoi_owns_identity_checks"])
        self.assertTrue(facts["ssis_exposes_closed_form"])
        self.assertAlmostEqual(facts["half_angle_rad"], math.asin(1.0 / 3.0), places=15)

    def test_rejects_nonpositive_speed_and_gravity(self):
        with self.assertRaises(ValueError):
            deep_water_transverse_wavelength(0.0)
        with self.assertRaises(ValueError):
            deep_water_transverse_wavelength(6.0, gravity_mps2=0.0)


if __name__ == "__main__":
    unittest.main()
