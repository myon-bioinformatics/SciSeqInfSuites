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

    def test_damped_second_order_continuity_and_scale_invariance(self):
        from ssislib.rlc_circuit_reference import rlc_natural_response
        from ssislib.torsion_pendulum_reference import torsion_pendulum_state

        # Near-critical overdamped (damping = w0 * (1 + 1e-10)) must agree smoothly with critical
        x_crit, v_crit, reg_crit = mp.damped_second_order_state(1.0, 0.5, 10.0, 10.0, 0.3)
        x_over, v_over, reg_over = mp.damped_second_order_state(1.0, 0.5, 10.0 * (1.0 + 1e-10), 10.0, 0.3)
        self.assertEqual(reg_crit, "critically_damped")
        self.assertEqual(reg_over, "overdamped")
        self.assertAlmostEqual(x_crit, x_over, places=8)
        self.assertAlmostEqual(v_crit, v_over, places=7)

        # High-frequency MHz RLC (disc ~ 1e12, relative check avoids false under/over classification)
        rlc = rlc_natural_response(1e-6, resistance_ohm=2000.0, inductance_h=1e-3, capacitance_f=1e-9, q0_c=1e-6)
        self.assertEqual(rlc["regime"], "critically_damped")
        tor = torsion_pendulum_state(0.5)
        self.assertEqual(tor["regime"], "underdamped")

    def test_quadratic_largest_nonneg_root_and_clamp_unit(self):
        from ssislib.immune_feedback_reference import immune_cytokine_steady_state
        from ssislib.two_stage_rc_reference import two_stage_rc_poles
        from ssislib.weak_acid_equilibrium_reference import weak_acid_ph

        self.assertAlmostEqual(mp.quadratic_largest_nonneg_root(1.0, 1e8, -1.0), 1e-8, places=22)
        self.assertAlmostEqual(mp.clamp_unit(1.0 + 1e-15), 1.0)
        with self.assertRaises(ValueError):
            mp.clamp_unit(1.01)

        ph = weak_acid_ph(concentration_m=1e-10, k_a=1e-2)
        self.assertTrue(0.0 < ph["ph"] < 7.5)
        imm = immune_cytokine_steady_state(antigen_drive=1e-9, feedback_gain=0.0, k_half=1e3)
        self.assertGreater(imm["cytokine_steady"], 0.0)
        rc = two_stage_rc_poles(r1_ohm=1.0, c1_f=1e-9, r2_ohm=1e6, c2_f=1e-3)
        self.assertGreater(rc["rate_slow_per_s"], 0.0)

    def test_boundary_clamping_and_launch_flight_time(self):
        from ssislib.bragg_diffraction_reference import bragg_diffraction_angles
        from ssislib.loop_collision_reference import loop_state
        from ssislib.rod_wall_reference import separation_state
        from ssislib.spring_launch_reference import analytic_launch

        # Exact 2*d == n*wl boundary (sin_th == 1.0 or 1.0 + 1e-16) must not raise ValueError
        bragg = bragg_diffraction_angles(lattice_d_nm=0.25, wavelength_nm=0.1, max_order=5)
        self.assertAlmostEqual(bragg["angles_deg"][-1], 90.0, places=10)

        loop = loop_state(4.0, 2.0, mass_a_kg=1.0, mass_b_kg=1.0, restitution=1.0)
        self.assertFalse(loop["clears_loop"])
        rod = separation_state(m_a=1.0, m_b=1.0, length=1.0, theta0=math.pi / 4)
        self.assertGreater(rod["omega_sep"], 0.0)
        spring = analytic_launch(30.0)
        self.assertGreater(spring["flight_time_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
