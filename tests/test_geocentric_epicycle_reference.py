"""Scientific acceptance of the circular geocentric Mars closed forms."""

from __future__ import annotations

import math, unittest

from ssislib.exam_science_common import G_GRAV
from ssislib.geocentric_epicycle_reference import (
    ASTRONOMICAL_UNIT_M,
    MARS_ORBIT_RADIUS_M,
    SOLAR_MASS_KG,
    circular_planet_state,
    geocentric_mars_reference,
    sidereal_period_s,
)
from ssislib.kepler_orbit_reference import kepler_orbit_elements
from ssislib.orbital_speed_reference import circular_orbit_speed


class GeocentricEpicycleReferenceTests(unittest.TestCase):
    def test_period_reuses_circular_kepler(self) -> None:
        speed = circular_orbit_speed(SOLAR_MASS_KG, ASTRONOMICAL_UNIT_M)
        elements = kepler_orbit_elements(
            mu_m3_s2=G_GRAV * SOLAR_MASS_KG,
            r0_m=ASTRONOMICAL_UNIT_M,
            v_perp0_mps=speed,
        )
        self.assertAlmostEqual(elements["eccentricity"], 0.0, places=12)
        self.assertAlmostEqual(
            sidereal_period_s(ASTRONOMICAL_UNIT_M),
            elements["period_s"],
            places=6,
        )
        earth_year = sidereal_period_s(ASTRONOMICAL_UNIT_M) / (24.0 * 3600.0)
        self.assertAlmostEqual(earth_year, 365.25, delta=0.2)

    def test_opposition_is_retrograde_and_conjunction_is_direct(self) -> None:
        opposition = geocentric_mars_reference(0.0)
        self.assertLess(opposition["longitude_rate_rad_s"], 0.0)
        self.assertEqual(opposition["retrograde"], 1.0)
        self.assertAlmostEqual(
            opposition["separation_m"],
            MARS_ORBIT_RADIUS_M - ASTRONOMICAL_UNIT_M,
            places=3,
        )
        conjunction = geocentric_mars_reference(0.5 * opposition["synodic_period_s"])
        self.assertGreater(conjunction["longitude_rate_rad_s"], 0.0)
        self.assertEqual(conjunction["retrograde"], 0.0)

    def test_longitude_rate_matches_a_centred_difference(self) -> None:
        time_s = 40.0 * 24.0 * 3600.0
        step = 60.0
        before = geocentric_mars_reference(time_s - step)["longitude_rad"]
        after = geocentric_mars_reference(time_s + step)["longitude_rad"]
        delta = math.atan2(math.sin(after - before), math.cos(after - before))
        rate = geocentric_mars_reference(time_s)["longitude_rate_rad_s"]
        self.assertAlmostEqual(rate, delta / (2.0 * step), places=12)

    def test_state_speed_matches_circular_orbit_speed(self) -> None:
        state = circular_planet_state(MARS_ORBIT_RADIUS_M, 0.0)
        self.assertAlmostEqual(
            math.hypot(state["vx_mps"], state["vy_mps"]),
            circular_orbit_speed(SOLAR_MASS_KG, MARS_ORBIT_RADIUS_M),
            places=9,
        )
        self.assertAlmostEqual(math.hypot(state["x_m"], state["y_m"]), MARS_ORBIT_RADIUS_M, places=3)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            geocentric_mars_reference(mars_radius_m=ASTRONOMICAL_UNIT_M)
        with self.assertRaises(ValueError):
            sidereal_period_s(0.0)
        with self.assertRaises(ValueError):
            circular_planet_state(ASTRONOMICAL_UNIT_M, math.inf)


if __name__ == "__main__":
    unittest.main()
