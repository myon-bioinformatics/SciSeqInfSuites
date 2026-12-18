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

    def test_rk4_grid_uses_signed_times_and_independent_snapshots(self):
        # y' = t has an exact quadratic solution, including reversed time.
        for start, end in ((0.3, 1.7), (1.7, 0.3)):
            with self.subTest(start=start, end=end):
                sol = calc.solve_ode_rk4(lambda t, y: [t], start, [2.0], end, steps=13)
                self.assertEqual(len(sol["t"]), 14)
                self.assertEqual(sol["t"][-1], end)
                for t, state in zip(sol["t"], sol["y"], strict=True):
                    self.assertAlmostEqual(state[0], 2.0 + (t * t - start * start) / 2,
                                           places=13)
                sol["y"][0][0] = -99.0
                self.assertNotEqual(sol["y"][1][0], -99.0)

    def test_rk4_zero_interval_does_not_evaluate_rhs(self):
        def undefined_rhs(t, state):
            self.fail("zero interval evaluated rhs")

        sol = calc.solve_ode_rk4(undefined_rhs, 2.0, [-3.0, 4.0], 2.0, steps=3)
        self.assertEqual(sol, {"t": [2.0] * 4, "y": [[-3.0, 4.0] for _ in range(4)]})

    def test_rk4_rejects_underflowed_steps_for_nonzero_intervals(self):
        smallest = math.ulp(0.0)
        for start, end in ((0.0, smallest), (smallest, 0.0)):
            with self.subTest(start=start, end=end):
                with self.assertRaisesRegex(ValueError, "RK4 time step"):
                    calc.solve_ode_rk4(lambda t, state: [1.0], start, [0.0], end,
                                       steps=2)

    def test_rk4_fourth_order_convergence_against_independent_exponential(self):
        errors = []
        for steps in (4, 8, 16):
            result = calc.solve_ode_rk4(lambda t, y: [-y[0]], 0.0, [1.0], 1.0,
                                       steps=steps)
            errors.append(abs(result["y"][-1][0] - math.exp(-1.0)))
        for coarse, fine in zip(errors, errors[1:]):
            self.assertGreater(coarse / fine, 14.0)
            self.assertLess(coarse / fine, 20.0)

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

    def test_piecewise_jump_boundary_contract(self):
        for method, weight in (("simpson", 3), ("trapezoid", 2)):
            for steps in (2, 200):
                for a, b, sign, branches in (
                    (-1.0, 1.0, 1, [0.0, 1.0]),
                    (1.0, -1.0, -1, [1.0, 0.0]),
                ):
                    with self.subTest(method=method, steps=steps, a=a):
                        kwargs = dict(breakpoints=[0.0], method=method,
                                      steps_per_interval=steps)
                        raw = calc.integrate_piecewise(
                            lambda x: float(x >= 0), a, b, **kwargs)
                        self.assertAlmostEqual(
                            raw["total"], sign * (1 + 1 / (weight * steps)))
                        exact = calc.integrate_piecewise(branches, a, b, **kwargs)
                        self.assertEqual(exact["total"], float(sign))
                        calls = [0, 0]

                        def branch(i):
                            def evaluate(x):
                                calls[i] += 1
                                return branches[i] + x
                            return evaluate

                        smooth = calc.integrate_piecewise(
                            [branch(0), branch(1)], a, b, **kwargs)
                        self.assertAlmostEqual(smooth["total"], float(sign))
                        self.assertEqual(calls, [steps + 1, steps + 1])

    def test_split_interval_and_piecewise_integration(self):
        # Forward, reversed, duplicate/out-of-range breakpoints, and zero-length interval.
        self.assertEqual(calc.split_interval(-1.0, 1.0, [2.0, 0.0, -0.5, 0.0, -5.0]), [(-1.0, -0.5), (-0.5, 0.0), (0.0, 1.0)])
        self.assertEqual(calc.split_interval(1.0, -1.0, [0.0, -0.5]), [(1.0, 0.0), (0.0, -0.5), (-0.5, -1.0)])
        self.assertEqual(calc.split_interval(3.0, 3.0, [1.0, 3.0]), [(3.0, 3.0)])

        # MIT Integration Bee 2026-nested |x| decomposition: [-1, 0] -> 0.0, [0, 1] -> 2026*x -> 1013.0.
        res = calc.integrate_piecewise(
            [0.0, lambda x: 2026.0 * x],
            -1.0,
            1.0,
            breakpoints=[0.0],
            steps_per_interval=4,
        )
        self.assertEqual(res["intervals"], [(-1.0, 0.0), (0.0, 1.0)])
        self.assertEqual(res["partial_results"][0], 0.0)
        self.assertAlmostEqual(res["partial_results"][1], 1013.0, places=12)
        self.assertAlmostEqual(res["total"], 1013.0, places=12)

        # Single non-smooth function split at kink x=0 gives exact Simpson result even with 2 steps.
        abs_res = calc.integrate_piecewise(abs, -1.0, 1.0, breakpoints=[0.0], steps_per_interval=2)
        self.assertAlmostEqual(abs_res["total"], 1.0, places=14)

        # Custom map_fn & map_reduce_domain.
        seen = []

        def tracking_map(fn, items):
            items_list = list(items)
            seen.append(len(items_list))
            return [fn(item) for item in items_list]

        mr = calc.map_reduce_domain([(0.0, 1.0), (1.0, 3.0)], lambda iv: iv[1] - iv[0], map_fn=tracking_map)
        self.assertEqual(seen, [2])
        self.assertEqual(mr["partial_results"], [1.0, 2.0])
        self.assertEqual(mr["total"], 3.0)

        # Optional NagoyAction parallel_map integration on Python 3.15+ when sibling checkout exists.
        import sys
        from pathlib import Path
        nagoya_root = Path(__file__).resolve().parents[3] / "NagoyAction"
        if sys.version_info >= (3, 15) and (nagoya_root / "nagoyalib" / "parallel.py").is_file():
            sys.path.insert(0, str(nagoya_root))
            from functools import partial
            from nagoyalib.parallel import parallel_map  # type: ignore

            par = calc.integrate_piecewise(
                [0.0, lambda x: 2026.0 * x],
                -1.0,
                1.0,
                breakpoints=[0.0],
                steps_per_interval=4,
                map_fn=partial(parallel_map, mode="thread", workers=2),
            )
            self.assertAlmostEqual(par["total"], 1013.0, places=12)

        # Negative cases.
        for bad in ("0.0", b"0", 1):
            with self.assertRaises(ValueError):
                calc.split_interval(0.0, 1.0, bad)
        with self.assertRaises(ValueError):
            calc.integrate_piecewise([lambda x: x], 0.0, 1.0, breakpoints=[0.5])
        with self.assertRaises(ValueError):
            calc.integrate_piecewise(abs, 0.0, 1.0, method="simpson", steps_per_interval=3)
        with self.assertRaises(ValueError):
            calc.map_reduce_domain([], lambda x: x)


if __name__ == "__main__":
    unittest.main()
