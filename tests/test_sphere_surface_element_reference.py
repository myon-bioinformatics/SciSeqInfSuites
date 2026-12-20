"""Scientific acceptance of spherical surface-element closed forms."""

import math
import unittest

from ssislib.calculus import integrate_simpson
from ssislib.sphere_surface_element_reference import (
    polar_sine_integral,
    sphere_area_from_polar_integral,
    sphere_constant_surface_integral,
    sphere_surface_area,
    sphere_surface_element_display_facts,
    spherical_area_element,
    spherical_patch_sides,
)


class SphereSurfaceElementReferenceTests(unittest.TestCase):
    def test_printed_sides_and_area_element(self):
        sides = spherical_patch_sides(2.0, math.pi / 2.0)
        self.assertAlmostEqual(sides["meridian_side_per_dtheta"], 2.0, places=15)
        self.assertAlmostEqual(sides["parallel_side_per_dphi"], 2.0, places=15)
        patch = spherical_area_element(2.0, math.pi / 2.0, 0.1, 0.2)
        self.assertAlmostEqual(patch["area_element"], 4.0 * 1.0 * 0.1 * 0.2, places=15)
        pole = spherical_area_element(2.0, 0.0, 0.1, 0.2)
        self.assertEqual(pole["area_element"], 0.0)

    def test_sphere_area_and_constant_integral(self):
        self.assertAlmostEqual(sphere_surface_area(1.0), 4.0 * math.pi, places=15)
        self.assertAlmostEqual(
            sphere_constant_surface_integral(1.5, 2.0),
            4.0 * math.pi * 1.5 * 1.5 * 2.0,
            places=15,
        )

    def test_polar_integral_reuses_simpson_and_matches_closed_area(self):
        reused = integrate_simpson(math.sin, 0.0, math.pi, steps=200)
        self.assertAlmostEqual(polar_sine_integral(steps=200), reused, places=15)
        self.assertAlmostEqual(polar_sine_integral(steps=200), 2.0, places=8)
        area = sphere_area_from_polar_integral(1.0, steps=400)
        self.assertAlmostEqual(area["area_from_integral"], area["closed_form_area"], places=9)
        self.assertAlmostEqual(area["closed_form_area"], 4.0 * math.pi, places=15)

    def test_display_facts_and_invalid_inputs(self):
        facts = sphere_surface_element_display_facts()
        self.assertTrue(facts["mostly_mathematics"])
        self.assertFalse(facts["invents_second_integrator"])
        with self.assertRaises(ValueError):
            sphere_surface_area(0.0)
        with self.assertRaises(ValueError):
            spherical_area_element(1.0, math.pi + 0.1, 0.1, 0.1)
        with self.assertRaises(ValueError):
            polar_sine_integral(steps=3)
        with self.assertRaises(ValueError):
            spherical_patch_sides(1.0, math.nan)


if __name__ == "__main__":
    unittest.main()
