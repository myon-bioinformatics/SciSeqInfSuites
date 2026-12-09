"""Opt-in regression against a real FFSS checkout; no network or installed extras.

Run from SSIS with the sibling checkout on PYTHONPATH:
PYTHONPATH=/path/to/FluidFullSpeedSimulation python -S -m unittest discover -s tests -p spring_launch_cross_repo.py -v

This is intentionally outside default discovery until the sibling API is on main.
"""
import json
import math
import unittest

from fluidlib.spring_launch_verlet import simulate_spring_launch
from ssislib import load_vendored
from ssislib.spring_launch_reference import analytic_launch

_conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
_xprobe = load_vendored("ssis_xprobe", "vendor/xprobe.py")

METRICS = ("v0_mps", "acceleration_time_s", "flight_time_s", "total_time_s", "range_m")
STEPS = (0.002, 0.001, 0.0005, 0.0001)


def errors(reference, observed):
    return {key: abs(observed[key] - reference[key]) for key in METRICS}


def acceptance(reference, observed):
    # Missing data is unknown, never a passing observation.
    facts = {key: abs(observed[key] - reference[key]) for key in METRICS if key in observed}
    facts["max_rel_energy_err"] = observed.get("max_rel_energy_err")
    if all(key in observed for key in METRICS):
        facts["phase_sum_error"] = abs(
            observed["total_time_s"] - observed["acceleration_time_s"] - observed["flight_time_s"])
    conditions = {key: {"col": key, "op": "<=", "value": 2e-6} for key in METRICS}
    conditions["energy"] = {"col": "max_rel_energy_err", "op": "<=", "value": 1e-5}
    conditions["phase_sum"] = {"col": "phase_sum_error", "op": "<=", "value": 1e-12}
    return _conditions.compare_conditions(facts, conditions)


class SpringLaunchCrossRepoTests(unittest.TestCase):
    def test_analytic_agreement_and_second_order_convergence(self):
        for angle, height in ((39.3, 0.0), (20.0, 0.5), (60.0, 0.25)):
            with self.subTest(angle=angle, height=height):
                inputs = {"gravity": 9.8, "natural_length_m": height}
                reference = analytic_launch(angle, **inputs)
                runs = [simulate_spring_launch(angle, dt=dt, **inputs) for dt in STEPS]
                results = acceptance(reference, runs[-1])
                self.assertTrue(all(value is True for value in results.values()), results)
                observations = [errors(reference, run) for run in runs]
                for previous, current in zip(observations[:2], observations[1:3]):
                    ratios = {key: previous[key] / current[key] for key in METRICS}
                    checks = {f"{key}:{op}": {"col": key, "op": op, "value": bound}
                              for key in METRICS for op, bound in ((">=", 3.0), ("<=", 5.0))}
                    verdicts = _conditions.compare_conditions(ratios, checks)
                    self.assertTrue(all(value is True for value in verdicts.values()), verdicts)
                self.assertGreater(runs[0]["max_rel_energy_err"], runs[-1]["max_rel_energy_err"])
                self.assertEqual(runs[-1]["trajectory"][-1], (runs[-1]["range_m"], 0.0))
                json.dumps({"analytic": reference, "numerical": runs[-1]}, allow_nan=False)

    def test_reject_old_time_definition_and_missing_evidence(self):
        reference = analytic_launch(39.3, gravity=9.8)
        observed = simulate_spring_launch(39.3, gravity=9.8)
        missing = dict(observed)
        del missing["flight_time_s"]
        cases = [
            {"name": "baseline", "value": observed, "expected": True},
            {"name": "old-total-as-flight", "value": dict(observed, flight_time_s=observed["total_time_s"]),
             "expected": False},
            {"name": "missing-flight", "value": missing, "expected": False},
            {"name": "energy-drift", "value": dict(observed, max_rel_energy_err=0.01), "expected": False},
        ]
        result = _xprobe.run_cases(
            lambda value: all(v is True for v in acceptance(reference, value).values()), cases)
        self.assertTrue(result["passed"], result)

    def test_no_successful_launch(self):
        angle, gravity, compression = 30.0, 8.0, 0.25
        threshold = 2.0 * gravity * math.sin(math.radians(angle)) / compression
        for k in (threshold / 4, threshold * 0.75, threshold):
            inputs = dict(gravity=gravity, compression_m=compression, spring_k=k)
            with self.subTest(k=k):
                reference = analytic_launch(angle, **inputs)
                self.assertTrue(all(reference[key] == 0.0 for key in METRICS))
                with self.assertRaises(ValueError):
                    simulate_spring_launch(angle, **inputs)


if __name__ == "__main__":
    unittest.main()
