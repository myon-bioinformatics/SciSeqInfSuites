"""Scientific acceptance of optical-fiber propagation closed forms."""

import math
import unittest

from ssislib.fiber_propagation_reference import (
    MODEL_FIBER_INDEX,
    MODEL_FIBER_LENGTH_M,
    fiber_propagation_display_facts,
    medium_light_speed_mps,
    model_fiber_delay_s,
    model_fiber_rate_per_s,
    propagation_delay_s,
    propagation_rate_per_s,
)
from ssislib.maxwell_vacuum_reference import vacuum_light_speed_mps


class FiberPropagationReferenceTests(unittest.TestCase):
    def test_speed_and_delay_match_the_index(self):
        c = vacuum_light_speed_mps()
        self.assertAlmostEqual(medium_light_speed_mps(1.0), c, places=6)
        self.assertAlmostEqual(medium_light_speed_mps(2.0), c / 2.0, places=6)
        self.assertAlmostEqual(propagation_delay_s(c, 1.0), 1.0, places=12)
        self.assertAlmostEqual(
            propagation_delay_s(MODEL_FIBER_LENGTH_M, MODEL_FIBER_INDEX),
            MODEL_FIBER_INDEX * MODEL_FIBER_LENGTH_M / c,
            places=15,
        )
        self.assertAlmostEqual(model_fiber_delay_s(), propagation_delay_s(8000.0, 1.468), places=15)
        delay = model_fiber_delay_s()
        self.assertAlmostEqual(model_fiber_rate_per_s() * delay, 1.0, places=12)
        self.assertAlmostEqual(propagation_rate_per_s(c, 1.0), 1.0, places=12)

    def test_representability_rejects_underflow_and_keeps_zero_length(self):
        tiny = math.ulp(0.0)
        self.assertEqual(medium_light_speed_mps(1.0, c_mps=tiny), tiny)
        self.assertEqual(propagation_delay_s(0.0, 1.0, c_mps=tiny), 0.0)
        self.assertEqual(propagation_delay_s(tiny, 1.0, c_mps=1.0), tiny)
        with self.assertRaisesRegex(ValueError, "speed.*positive"):
            medium_light_speed_mps(2.0, c_mps=tiny)
        with self.assertRaisesRegex(ValueError, "speed.*positive"):
            propagation_delay_s(1.0, 2.0, c_mps=tiny)
        with self.assertRaisesRegex(ValueError, "delay.*represent"):
            propagation_delay_s(tiny, 1.0, c_mps=1e308)
        with self.assertRaisesRegex(ValueError, "delay.*represent"):
            propagation_rate_per_s(tiny, 1.0, c_mps=1e308)
        with self.assertRaisesRegex(ValueError, "finite"):
            propagation_rate_per_s(tiny, 1.0, c_mps=1.0)

    def test_display_facts_and_invalid_inputs(self):
        facts = fiber_propagation_display_facts()
        self.assertFalse(facts["video_prints_fiber_length"])
        self.assertFalse(facts["video_prints_refractive_index"])
        self.assertFalse(facts["ssis_owns_message_walk"])
        with self.assertRaises(ValueError):
            medium_light_speed_mps(0.9)
        with self.assertRaises(ValueError):
            propagation_delay_s(-1.0, 1.5)
        with self.assertRaises(ValueError):
            propagation_rate_per_s(0.0, 1.5)
        with self.assertRaises(ValueError):
            medium_light_speed_mps(1.5, c_mps=0.0)


if __name__ == "__main__":
    unittest.main()
