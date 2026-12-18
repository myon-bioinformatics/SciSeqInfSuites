"""Scientific acceptance of Einstein GR / Lorentz closed-form reference."""

import math
import unittest

from ssislib.einstein_gr_reference import (
    C_MPS,
    G_NEWTON,
    WHITE_HOLE_FLAG,
    WORMHOLE_FLAG,
    lorentz_time_factor,
    prediction_catalog,
    proper_time,
    schwarzschild_radius_m,
    schwarzschild_shadow_radius_m,
    shadow_over_horizon_ratio,
)


class EinsteinGrReferenceTests(unittest.TestCase):
    def test_lorentz_time_factor_landmarks(self):
        self.assertAlmostEqual(lorentz_time_factor(0.0), 1.0, places=15)
        self.assertAlmostEqual(lorentz_time_factor(0.6), 0.8, places=15)
        self.assertAlmostEqual(lorentz_time_factor(-0.6), 0.8, places=15)

    def test_proper_time_scales_coordinate_time(self):
        self.assertAlmostEqual(proper_time(10.0, 0.6), 8.0, places=15)
        self.assertAlmostEqual(proper_time(0.0, 0.99), 0.0, places=15)

    def test_calculus_matches_closed_forms(self):
        # Physics closed forms may freely use SSIS calculus (not entrance-exam limited).
        from ssislib import calculus

        beta = 0.6
        factor = lorentz_time_factor(beta)
        integrated = calculus.integrate_simpson(
            lambda _t: lorentz_time_factor(beta), 0.0, 10.0, steps=64
        )
        self.assertAlmostEqual(integrated, proper_time(10.0, beta), places=12)
        numeric = calculus.derivative(lorentz_time_factor, beta, h=1e-7)
        analytic = -beta / factor
        self.assertAlmostEqual(numeric, analytic, places=6)

    def test_schwarzschild_sun_scale_and_shadow_ratio(self):
        # Solar mass ≈ 1.98847e30 kg → r_s ≈ 2.95 km.
        m_sun = 1.98847e30
        r_s = schwarzschild_radius_m(m_sun)
        self.assertAlmostEqual(r_s, 2.0 * G_NEWTON * m_sun / (C_MPS * C_MPS), places=9)
        self.assertAlmostEqual(r_s / 1000.0, 2.953, places=2)

        r_sh = schwarzschild_shadow_radius_m(m_sun)
        ratio = shadow_over_horizon_ratio()
        self.assertAlmostEqual(ratio, math.sqrt(27.0) / 2.0, places=15)
        self.assertAlmostEqual(r_sh / r_s, ratio, places=12)
        self.assertAlmostEqual(
            r_sh,
            math.sqrt(27.0) * G_NEWTON * m_sun / (C_MPS * C_MPS),
            places=9,
        )

    def test_custom_constants_propagate(self):
        r_s = schwarzschild_radius_m(1.0, g_newton=1.0, c_mps=1.0)
        self.assertAlmostEqual(r_s, 2.0, places=15)
        r_sh = schwarzschild_shadow_radius_m(1.0, g_newton=1.0, c_mps=1.0)
        self.assertAlmostEqual(r_sh, math.sqrt(27.0), places=15)

    def test_topology_flags_are_names_only(self):
        self.assertEqual(WHITE_HOLE_FLAG, "white_hole")
        self.assertEqual(WORMHOLE_FLAG, "wormhole")

    def test_prediction_catalog_four_confirmed(self):
        rows = prediction_catalog()
        self.assertEqual(len(rows), 6)
        confirmed = [row["id"] for row in rows if row["status"] == "confirmed"]
        unconfirmed = [row["id"] for row in rows if row["status"] == "unconfirmed"]
        self.assertEqual(len(confirmed), 4)
        self.assertEqual(set(unconfirmed), {"white_holes", "wormholes"})

    def test_invalid_domains(self):
        with self.assertRaises(ValueError):
            lorentz_time_factor(1.0)
        with self.assertRaises(ValueError):
            lorentz_time_factor(-1.0)
        with self.assertRaises(ValueError):
            lorentz_time_factor(1.5)
        with self.assertRaises(ValueError):
            proper_time(1.0, float("nan"))
        with self.assertRaises(ValueError):
            schwarzschild_radius_m(0.0)
        with self.assertRaises(ValueError):
            schwarzschild_radius_m(-1.0)
        with self.assertRaises(ValueError):
            schwarzschild_shadow_radius_m(1.0, c_mps=0.0)
        with self.assertRaises(ValueError):
            schwarzschild_radius_m(1.0, g_newton=-1.0)


if __name__ == "__main__":
    unittest.main()
