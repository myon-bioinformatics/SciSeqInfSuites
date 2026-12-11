import unittest

from ssislib import inverted_pendulum_reference as ref


class InvertedPendulumReferenceTests(unittest.TestCase):
    def test_equal_half_periods_give_half_tilt_and_zero_final_velocity(self):
        self.assertAlmostEqual(ref.stop_tilt_ratio(0.5, 0.5), 0.5, places=12)
        traj = ref.pendulum_stop_trajectory(0.1, 1.0, half_period=0.5, steps_per_phase=20)
        self.assertAlmostEqual(traj["theta1"], 0.05, places=12)
        self.assertAlmostEqual(traj["final_theta"], 0.0, places=12)
        self.assertAlmostEqual(traj["final_cart_vel"], 0.0, places=12)

    def test_rejects_invalid_inputs(self):
        for bad in (0.0, -1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                ref.stop_tilt_ratio(bad, 1.0)
            with self.assertRaises(ValueError):
                ref.pendulum_stop_trajectory(bad, 1.0)
        with self.assertRaises(ValueError):
            ref.pendulum_stop_trajectory(0.1, 1.0, steps_per_phase=1)


if __name__ == "__main__":
    unittest.main()
