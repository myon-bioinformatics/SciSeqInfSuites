"""Scientific acceptance of Newton's cooling closed forms."""

import math
import unittest

from ssislib.newton_cooling_reference import newton_cooling_rate, newton_cooling_temperature


class NewtonCoolingReferenceTests(unittest.TestCase):
    def test_closed_form_and_initial_rate(self):
        rate = newton_cooling_rate(350.0, 300.0, 0.1)
        self.assertAlmostEqual(rate, -5.0, places=15)
        temperature = newton_cooling_temperature(350.0, 300.0, 0.1, 10.0)
        expected = 300.0 + 50.0 * math.exp(-1.0)
        self.assertAlmostEqual(temperature, expected, places=12)
        self.assertAlmostEqual(newton_cooling_temperature(350.0, 300.0, 0.1, 0.0), 350.0, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            newton_cooling_rate(300.0, 300.0, 0.0)
        with self.assertRaises(ValueError):
            newton_cooling_temperature(300.0, 280.0, 0.1, -1.0)
        with self.assertRaises(ValueError):
            newton_cooling_temperature(0.0, 280.0, 0.1, 1.0)


if __name__ == "__main__":
    unittest.main()
