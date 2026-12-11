import math
import unittest

from ssislib import calculus as calc


class CalculusTests(unittest.TestCase):
    def test_derivatives_and_integrals(self):
        self.assertAlmostEqual(calc.derivative(math.sin, 1.0), math.cos(1.0), places=9)
        self.assertAlmostEqual(calc.second_derivative(math.sin, 1.0), -math.sin(1.0), places=6)
        self.assertAlmostEqual(calc.integrate_trapezoid(math.sin, 0.0, math.pi, steps=400), 2.0, places=4)
        self.assertAlmostEqual(calc.integrate_simpson(lambda x: x ** 3, 0.0, 2.0, steps=10), 4.0, places=12)

    def test_cumulative_integral_and_rk4_harmonic_oscillator(self):
        xs = [0.0, 1.0, 2.0, 3.0]
        ys = [2.0, 2.0, 2.0, 2.0]
        self.assertEqual(calc.cumulative_integral(xs, ys), [0.0, 2.0, 4.0, 6.0])

        # y'' = -y with y(0)=1, y'(0)=0 -> y(t)=cos(t)
        sol = calc.solve_ode_rk4(lambda t, y: [y[1], -y[0]], 0.0, [1.0, 0.0], math.pi, steps=200)
        self.assertAlmostEqual(sol["y"][-1][0], -1.0, places=8)
        self.assertAlmostEqual(sol["y"][-1][1], 0.0, places=8)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            calc.derivative(math.sin, float("nan"))
        with self.assertRaises(ValueError):
            calc.integrate_simpson(math.sin, 0.0, 1.0, steps=3)
        with self.assertRaises(ValueError):
            calc.cumulative_integral([0.0, 1.0], [1.0])
        with self.assertRaises(ValueError):
            calc.solve_ode_rk4(lambda t, y: y, 0.0, [], 1.0)

    def test_rk4_checks_rhs_dimension_at_each_stage(self):
        for bad_stage in range(1, 5):
            for wrong in ([1.0], [1.0, 0.0, 0.0]):
                calls = 0

                def rhs(t, y):
                    nonlocal calls
                    calls += 1
                    return iter(wrong if calls == bad_stage else [1.0, 0.0])

                with self.subTest(stage=bad_stage, width=len(wrong)):
                    with self.assertRaisesRegex(ValueError, f"k{bad_stage}: rhs must return 2"):
                        calc.solve_ode_rk4(rhs, 0.0, [0.0, 0.0], 1.0, steps=1)
                    self.assertEqual(calls, bad_stage)

    def test_rk4_rejects_nonfinite_stage_states_and_time_steps(self):
        with self.assertRaisesRegex(ValueError, "RK4 time step"):
            calc.solve_ode_rk4(lambda t, y: [0.0], -1e308, [0.0], 1e308, steps=1)
        with self.assertRaisesRegex(ValueError, r"k2 state"):
            calc.solve_ode_rk4(lambda t, y: [1e308], 0.0, [1e308], 2.0, steps=1)


if __name__ == "__main__":
    unittest.main()
