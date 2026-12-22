"""Scientific acceptance of the radar echo closed forms."""
import unittest

from ssislib.exam_science_common import C_LIGHT
from ssislib.radar_echo_reference import (
    PRINTED_C_MPS,
    pulse_cycles,
    radar_echo_facts,
    radar_range_m,
    unambiguous_range_m,
)


class RadarEchoReferenceTests(unittest.TestCase):
    def test_printed_delays_round_to_the_displayed_kilometres(self):
        facts = radar_echo_facts()
        for delay_us, shown in zip(facts["printed_delays_us"], facts["printed_ranges_km"], strict=True):
            delay_s = delay_us * 1.0e-6
            self.assertEqual(round(radar_range_m(delay_s) / 1000.0, 2), shown)
            self.assertEqual(round(radar_range_m(delay_s, c_mps=PRINTED_C_MPS) / 1000.0, 2), shown)
        self.assertEqual(round(radar_range_m(200.0e-6, c_mps=PRINTED_C_MPS) / 1000.0, 2), 29.98)

    def test_unambiguous_range_and_carrier_cycles(self):
        self.assertEqual(round(unambiguous_range_m(1000.0) / 1000.0), 150)
        self.assertEqual(round(unambiguous_range_m(1000.0, c_mps=PRINTED_C_MPS) / 1000.0, 1), 149.9)
        self.assertEqual(pulse_cycles(3.0e9, 1.0e-6), 3000.0)
        self.assertEqual(1.0 / 1.0e-3, 1000.0)
        self.assertNotEqual(1000.0, 3.0e9)
        self.assertEqual(C_LIGHT, 299792458.0)

    def test_facts_keep_the_repetition_rate_apart_from_the_carrier(self):
        facts = radar_echo_facts()
        self.assertTrue(facts["prf_is_independent_of_carrier"])
        self.assertEqual(facts["drawn_cycles"], 12)
        self.assertTrue(facts["aoi_owns_identity_checks"])

    def test_rejects_nonpositive_delay_and_prf(self):
        with self.assertRaises(ValueError):
            radar_range_m(0.0)
        with self.assertRaises(ValueError):
            unambiguous_range_m(-1.0)


if __name__ == "__main__":
    unittest.main()
