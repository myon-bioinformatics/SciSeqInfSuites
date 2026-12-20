"""Scientific acceptance of Euler-spiral Fresnel diffraction closed forms."""

import math
import unittest

from ssislib.calculus import integrate_simpson
from ssislib.fresnel_diffraction_reference import (
    OPEN_LIGHT_INTENSITY,
    SHADOW_EDGE_INTENSITY,
    VIDEO_FIRST_PEAK_LABEL,
    euler_spiral_curvature,
    euler_spiral_point,
    fresnel_cosine_integral,
    fresnel_first_intensity_peak,
    fresnel_knife_edge_intensity,
    fresnel_shadow_edge_and_open_light,
    fresnel_sine_integral,
    fresnel_sine_square_infinite_integral,
    road_clothoid_curvature,
)


class FresnelDiffractionReferenceTests(unittest.TestCase):
    def test_integrals_reuse_integrate_simpson_and_match_origin(self):
        self.assertEqual(fresnel_cosine_integral(0.0), 0.0)
        self.assertEqual(fresnel_sine_integral(0.0), 0.0)
        reused_c = integrate_simpson(
            lambda u: math.cos(0.5 * math.pi * u * u), 0.0, 1.0, steps=400
        )
        reused_s = integrate_simpson(
            lambda u: math.sin(0.5 * math.pi * u * u), 0.0, 1.0, steps=400
        )
        self.assertAlmostEqual(fresnel_cosine_integral(1.0, steps=400), reused_c, places=15)
        self.assertAlmostEqual(fresnel_sine_integral(1.0, steps=400), reused_s, places=15)
        # Odd integrands: C(-t) = -C(t), S(-t) = -S(t).
        self.assertAlmostEqual(
            fresnel_cosine_integral(-1.0, steps=400),
            -fresnel_cosine_integral(1.0, steps=400),
            places=12,
        )

    def test_spiral_limit_and_curvature(self):
        # C,S → 1/2 with a remainder of order 1/(π t).
        t_far = 20.0
        far = euler_spiral_point(t_far)
        remainder = 1.05 / (math.pi * t_far)
        self.assertLess(abs(far["c"] - 0.5), remainder)
        self.assertLess(abs(far["s"] - 0.5), remainder)
        nearer = euler_spiral_point(8.0)
        self.assertLess(abs(far["s"] - 0.5), abs(nearer["s"] - 0.5))
        self.assertAlmostEqual(euler_spiral_curvature(1.22), math.pi * 1.22, places=15)
        self.assertAlmostEqual(road_clothoid_curvature(1.22), math.pi * 1.22, places=15)
        self.assertEqual(euler_spiral_curvature(0.0), 0.0)

    def test_shadow_edge_open_light_and_first_peak(self):
        edge = fresnel_knife_edge_intensity(0.0)
        self.assertAlmostEqual(edge["intensity"], SHADOW_EDGE_INTENSITY, places=15)
        self.assertAlmostEqual(edge["intensity"], 0.25, places=15)
        summary = fresnel_shadow_edge_and_open_light()
        self.assertAlmostEqual(summary["shadow_edge_intensity"], 0.25, places=15)
        self.assertEqual(summary["open_light_intensity_limit"], OPEN_LIGHT_INTENSITY)
        self.assertEqual(OPEN_LIGHT_INTENSITY, 1.0)
        # Finite t still oscillates; require the sample to sit near the open-light limit.
        self.assertLess(abs(summary["open_light_intensity"] - 1.0), 0.03)
        nearer = fresnel_shadow_edge_and_open_light(open_light_t=8.0)
        self.assertLess(
            abs(summary["open_light_intensity"] - 1.0),
            abs(nearer["open_light_intensity"] - 1.0),
        )
        peak = fresnel_first_intensity_peak()
        self.assertAlmostEqual(peak["peak_t"], 1.22, places=2)
        self.assertAlmostEqual(peak["peak_intensity"], 1.370, places=3)
        self.assertEqual(peak["video_first_peak_label"], 1.37)
        self.assertEqual(VIDEO_FIRST_PEAK_LABEL, 1.37)
        # Video prints 1.37, not the caption words "37 percent".
        self.assertFalse(summary["video_prints_words_37_percent"])
        self.assertTrue(summary["caption_says_37_percent_brighter"])

    def test_sine_square_infinite_integral(self):
        value = fresnel_sine_square_infinite_integral()
        self.assertAlmostEqual(value, math.sqrt(math.pi / 8.0), places=15)
        self.assertAlmostEqual(value, 0.6267, places=4)
        # S(∞) = 1/2 = sqrt(2/π) * ∫ sin(x²) dx, so the closed forms agree.
        self.assertAlmostEqual(math.sqrt(2.0 / math.pi) * value, 0.5, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            fresnel_cosine_integral(math.nan)
        with self.assertRaises(ValueError):
            fresnel_sine_integral(1.0, steps=3)
        with self.assertRaises(ValueError):
            fresnel_first_intensity_peak(scan_step=3.0, t_max=2.0)
        with self.assertRaises(ValueError):
            fresnel_shadow_edge_and_open_light(open_light_t=0.0)
        with self.assertRaises(ValueError):
            euler_spiral_curvature(math.inf)


if __name__ == "__main__":
    unittest.main()
