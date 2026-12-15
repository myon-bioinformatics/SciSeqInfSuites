import math
import unittest

from ssislib import math_primitives as mp
from ssislib.consecutive_reaction_reference import consecutive_reaction_state
from ssislib.double_pendulum_reference import double_pendulum_small_modes
from ssislib.nonlinear_pendulum_reference import nonlinear_pendulum_period
from ssislib.pendulum_wall_reference import impact_speed


class MathPrimitivesTests(unittest.TestCase):
    def test_versine_and_cos_diff_avoid_cancellation_near_zero(self):
        theta = 1e-8
        # True versine ~ theta^2 / 2 = 5e-17 (naive 1 - cos(theta) rounds to 0.0 in float64)
        self.assertAlmostEqual(mp.versine(theta), 0.5e-16, places=28)
        res = nonlinear_pendulum_period(length_m=1.0, gravity_mps2=10.0, theta0_rad=theta, mass_kg=1.0)
        self.assertGreater(res["initial_energy_j"], 0.0)

        # cos_diff for close angles: naive cos(theta) - cos(theta + eps) loses digits
        eps = 1e-9
        t0 = 1.0 + eps
        self.assertAlmostEqual(mp.cos_diff(1.0, t0), math.sin(1.0) * (t0 - 1.0), places=16)
        self.assertGreater(impact_speed(1.0, t0, 1.0, g=9.8), 0.0)

    def test_quadratic_positive_roots_vieta_precision(self):
        b = 1e8
        c = 2.0
        small, large = mp.quadratic_positive_roots(b, c)
        self.assertAlmostEqual(small * large, c, places=15)
        self.assertAlmostEqual(small, 2e-8, places=22)

        modes = double_pendulum_small_modes(m1_kg=1e6, m2_kg=1.0, l1_m=1.0, l2_m=1.0, g_mps2=9.8)
        self.assertGreater(modes["omega_low_rad_s"], 0.0)
        self.assertGreater(modes["omega_high_rad_s"], modes["omega_low_rad_s"])

    def test_exp_diff_ratio_and_log_ratio_smooth_across_degenerate_rates(self):
        t = 2.5
        exact = t * math.exp(-0.5 * t)
        self.assertAlmostEqual(mp.exp_diff_ratio(0.5, 0.5, t), exact, places=15)
        for delta in (1e-14, 1e-10, 1e-6, -1e-10):
            val = mp.exp_diff_ratio(0.5, 0.5 + delta, t)
            self.assertAlmostEqual(val, exact * math.exp(-0.5 * min(0.0, delta) * t), places=4)
            self.assertTrue(math.isfinite(val) and val > 0.0)

        self.assertAlmostEqual(mp.log_ratio_over_diff(0.5, 0.5), 2.0, places=15)
        self.assertAlmostEqual(mp.log_ratio_over_diff(0.5, 0.5 + 1e-10), 2.0, places=8)

        # Consecutive reaction stays smooth across k1 == k2 and k1 ~ k2 (outside old 1e-12 branch)
        s_eq = consecutive_reaction_state(1.0, a0=2.0, k1=0.5, k2=0.5)
        s_near = consecutive_reaction_state(1.0, a0=2.0, k1=0.5, k2=0.5 + 1e-10)
        self.assertAlmostEqual(s_eq["b"], s_near["b"], places=8)
        self.assertAlmostEqual(s_eq["b_max"], s_near["b_max"], places=8)


if __name__ == "__main__":
    unittest.main()
