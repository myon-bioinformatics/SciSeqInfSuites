"""Scientific acceptance of the rocket-build speed labels and reused closed forms."""

import math
import unittest

from ssislib.orbital_speed_reference import circular_orbit_speed, escape_speed
from ssislib.rocket_build_reference import (
    MODEL_EARTH_MASS_KG,
    MODEL_EARTH_RADIUS_M,
    kmh_to_mps,
    model_burnout,
    model_circular_orbit_mps,
    model_escape_mps,
    printed_exhaust_mps,
    printed_orbit_mps,
    rocket_build_display_facts,
)
from ssislib.rocket_ascent_reference import rocket_tsiolkovsky_burnout


class RocketBuildReferenceTests(unittest.TestCase):
    def test_printed_speeds_and_reused_closed_forms(self):
        self.assertAlmostEqual(kmh_to_mps(3600.0), 1000.0, places=12)
        self.assertAlmostEqual(printed_exhaust_mps(), 10000.0 / 3.6, places=12)
        self.assertAlmostEqual(printed_orbit_mps(), 28000.0 / 3.6, places=12)
        self.assertGreater(printed_orbit_mps(), printed_exhaust_mps())
        circular = circular_orbit_speed(MODEL_EARTH_MASS_KG, MODEL_EARTH_RADIUS_M)
        self.assertAlmostEqual(model_circular_orbit_mps(), circular, places=12)
        self.assertAlmostEqual(model_escape_mps(), escape_speed(MODEL_EARTH_MASS_KG, MODEL_EARTH_RADIUS_M), places=12)
        self.assertAlmostEqual(model_escape_mps(), math.sqrt(2.0) * circular, places=9)
        self.assertEqual(model_burnout(), rocket_tsiolkovsky_burnout())
        facts = rocket_build_display_facts()
        self.assertFalse(facts["video_prints_orbit_radius"])
        self.assertFalse(facts["video_prints_earth_mass"])
        self.assertEqual(facts["printed_oxygen_c"], -183.0)


if __name__ == "__main__":
    unittest.main()
