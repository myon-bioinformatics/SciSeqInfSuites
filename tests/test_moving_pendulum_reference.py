import math
import unittest

from ssislib import moving_pendulum_reference as mpr


class MovingPendulumReferenceTests(unittest.TestCase):
    def test_apparent_gravity_and_turning_point_cart_force(self):
        g = 9.8
        a = 9.8 * math.sqrt(3.0) / 3.0  # a / g = 1 / sqrt(3) -> alpha = pi / 6
        g_eff, alpha = mpr.apparent_gravity(a=a, g=g)
        self.assertAlmostEqual(alpha, math.pi / 6.0, places=12)
        self.assertAlmostEqual(g_eff, 2.0 * g / math.sqrt(3.0), places=12)

        # At t=0 (theta=0, omega=0), string is vertical so horizontal tension is zero: F = M * a.
        f0 = mpr.cart_forces(cart_mass=2.0, bob_mass=0.5, length=1.0, a=a, theta=0.0, omega=0.0, g=g)
        self.assertAlmostEqual(f0["driving_force"], 2.0 * a, places=12)
        self.assertAlmostEqual(f0["tension"], 0.5 * g, places=12)

        # At the turning point theta = 2 * alpha, omega = 0: T = m * g, F = M * a + m * g * sin(2 * alpha).
        f_turn = mpr.cart_forces(cart_mass=2.0, bob_mass=0.5, length=1.0, a=a, theta=2.0 * alpha, omega=0.0, g=g)
        expected_f = 2.0 * a + 0.5 * g * math.sin(2.0 * alpha)
        self.assertAlmostEqual(f_turn["tension"], 0.5 * g, places=12)
        self.assertAlmostEqual(f_turn["driving_force"], expected_f, places=12)
        # Verify consistency with F = M*a + T*sin(theta).
        self.assertAlmostEqual(f_turn["driving_force"], 2.0 * a + f_turn["tension"] * math.sin(2.0 * alpha), places=12)

    def test_exact_elliptic_period_matches_small_angle_limit_and_rk4(self):
        length = 1.2
        a = 4.9
        g = 9.8
        t_small = mpr.small_angle_period(length, a=a, g=g)
        t_tiny = mpr.exact_period(length, amplitude=1e-6, a=a, g=g)
        self.assertAlmostEqual(t_tiny, t_small, places=10)

        # Large amplitude (pi / 2) is significantly longer than small-angle period and matches RK4 integration.
        amp = math.pi / 2.0
        t_exact = mpr.exact_period(length, amplitude=amp, a=a, g=g)
        self.assertGreater(t_exact, 1.15 * t_small)
        _, alpha = mpr.apparent_gravity(a=a, g=g)
        dt = t_exact / 2000.0
        traj = mpr.simulate_rk4(length, theta0=alpha + amp, omega0=0.0, a=a, g=g, dt=dt, steps=2000)
        _, theta_end, omega_end = traj[-1]
        self.assertAlmostEqual(theta_end, alpha + amp, places=6)
        self.assertAlmostEqual(omega_end, 0.0, places=5)

    def test_separatrix_tanh_satisfies_exact_ode_and_energy(self):
        length = 1.5
        a = 3.0
        g = 9.8
        g_eff, alpha = mpr.apparent_gravity(a=a, g=g)
        omega_eff_sq = g_eff / length
        for t in (-1.2, 0.0, 0.7, 2.0):
            s = mpr.separatrix_state(t, length, a=a, g=g)
            # Energy E / (m * l^2) = 0.5 * omega^2 - omega_eff^2 * cos(theta - alpha) == omega_eff^2.
            energy = 0.5 * s["omega"] ** 2 - omega_eff_sq * math.cos(s["theta"] - alpha)
            self.assertAlmostEqual(energy, omega_eff_sq, places=12)
            self.assertAlmostEqual(s["alpha_dd"], mpr.angular_acceleration(s["theta"], length, a=a, g=g), places=12)

    def test_harmonic_inverse_and_validation(self):
        t_hit = mpr.harmonic_time_to_angle(0.0, length=1.0, amplitude=0.2, a=0.0, g=9.8)
        self.assertAlmostEqual(mpr.harmonic_angle(t_hit, length=1.0, amplitude=0.2, a=0.0, g=9.8), 0.0, places=12)
        self.assertAlmostEqual(mpr.sub_pendulum_length(2.5, 0.7), 1.8, places=12)
        with self.assertRaises(ValueError):
            mpr.sub_pendulum_length(1.0, 1.0)
        with self.assertRaises(ValueError):
            mpr.exact_period(1.0, amplitude=math.pi)
        with self.assertRaises(ValueError):
            mpr.complete_elliptic_k(1.0)


if __name__ == "__main__":
    unittest.main()
