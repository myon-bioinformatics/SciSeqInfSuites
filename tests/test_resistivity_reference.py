"""Scientific acceptance of resistivity closed forms."""

import unittest

from ssislib.resistivity_reference import resistance_from_resistivity, resistivity_from_resistance


class ResistivityReferenceTests(unittest.TestCase):
    def test_round_trip(self):
        resistance = resistance_from_resistivity(1.7e-8, 2.0, 1.0e-6)
        self.assertAlmostEqual(resistance, 0.034, places=12)
        self.assertAlmostEqual(
            resistivity_from_resistance(resistance, 2.0, 1.0e-6),
            1.7e-8,
            places=18,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            resistance_from_resistivity(1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            resistivity_from_resistance(-1.0, 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
