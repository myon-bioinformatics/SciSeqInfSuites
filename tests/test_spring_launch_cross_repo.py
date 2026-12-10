"""Exercise the actual staged FFSS and DRAgoWing sources with locked SSIS checks.

The native CI lane stages the providers. Offline unit suites without that
explicit staging skip these integration tests; a declared but incomplete
staging is an error.
"""
import base64
import json
import math
import os
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from ssislib import load_vendored
from ssislib.spring_launch_reference import analytic_launch

_cli = load_vendored("ssis_cli_args", "vendor/cli_args.py")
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
    conditions["energy_nonnegative"] = {"col": "max_rel_energy_err", "op": ">=", "value": 0.0}
    conditions["phase_sum"] = {"col": "phase_sum_error", "op": "<=", "value": 1e-12}
    return _conditions.compare_conditions(facts, conditions)


class SpringLaunchCrossRepoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("SSIS_STRUCTURE_PROVIDER_ROOT")
        if not value:
            raise unittest.SkipTest("sibling providers not staged")
        root = Path(value).resolve(strict=True)
        for provider in ("FluidFullSpeedSimulation", "DRAgoWing"):
            checkout = root / provider
            result = _cli.run_command(
                _cli.Command(["git", "-C", str(checkout), "rev-parse", "HEAD"]),
                check=True, timeout=10, max_output_bytes=4096,
            )
            sha = result.stdout.strip()
            if not re.fullmatch(r"[0-9a-f]{40}", sha):
                raise ValueError(f"missing checkout identity: {provider}")
            print(f"{provider} {sha}")
        cls.ffss = _cli.load_vendored(
            "ssis_test_spring_verlet", root / "FluidFullSpeedSimulation/fluidlib/spring_launch_verlet.py")
        cls.dra = _cli.load_vendored("ssis_test_spring_dragowing", root / "DRAgoWing/dragowing.py")
        cls.md = _cli.load_vendored(
            "ssis_test_spring_markdown", root / "DRAgoWing/vendor/markdown/markdown.py")

    def test_analytic_agreement_and_second_order_convergence(self):
        for angle, inputs in (
                (39.3, {"gravity": 9.8, "natural_length_m": 0.0}),
                (20.0, {"gravity": 9.8, "natural_length_m": 0.5}),
                (60.0, {"gravity": 9.8, "natural_length_m": 0.25}),
                (30.0, {"gravity": 8.0, "spring_k": 32.032})):
            with self.subTest(angle=angle, inputs=inputs):
                reference = analytic_launch(angle, **inputs)
                runs = [self.ffss.simulate_spring_launch(angle, dt=dt, **inputs) for dt in STEPS]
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
        observed = self.ffss.simulate_spring_launch(39.3, gravity=9.8)
        missing = dict(observed)
        del missing["flight_time_s"]
        cases = [
            {"name": "baseline", "value": observed, "expected": True},
            {"name": "old-total-as-flight", "value": dict(observed, flight_time_s=observed["total_time_s"]),
             "expected": False},
            {"name": "missing-flight", "value": missing, "expected": False},
            {"name": "energy-drift", "value": dict(observed, max_rel_energy_err=0.01), "expected": False},
            {"name": "negative-energy-drift", "value": dict(observed, max_rel_energy_err=-0.01), "expected": False},
            {"name": "missing-energy", "value": dict(observed, max_rel_energy_err=None), "expected": False},
        ]
        result = _xprobe.run_cases(
            lambda value: all(v is True for v in acceptance(reference, value).values()), cases)
        self.assertTrue(result["passed"], result)

    def test_rich_markdown_preserves_observed_phase_times_and_trajectory(self):
        reference = analytic_launch(39.3, gravity=9.8)
        observed = self.ffss.simulate_spring_launch(39.3, gravity=9.8)
        rows = (reference, observed)
        parts = [
            {"name": label, "values": [r[key] for r in rows]}
            for label, key in (("Acceleration", "acceleration_time_s"), ("Flight", "flight_time_s"))
        ]
        timing = self.dra.figure_markdown(
            "stacked-bar", labels=["SSIS", "FFSS"], series=parts,
            title="Spring-launch phase times", value_suffix=" s")
        x, y = zip(*observed["trajectory"])
        trajectory = self.dra.figure_markdown(
            "series", x=list(x), y=list(y), title="Numerical flight",
            x_title="Range [m]", y_title="Height [m]")
        timing_spec = self.dra.figure_fence_spec("\n".join(timing.splitlines()[1:-1]))
        self.assertEqual([t["x"] for t in timing_spec["data"]], [p["values"] for p in parts])
        for i, row in enumerate(rows):
            self.assertAlmostEqual(sum(t["x"][i] for t in timing_spec["data"]), row["total_time_s"])
        trajectory_spec = self.dra.figure_fence_spec("\n".join(trajectory.splitlines()[1:-1]))
        self.assertEqual(trajectory_spec["data"][0]["x"], list(x))
        self.assertEqual(trajectory_spec["data"][0]["y"], list(y))
        html = self.md.markdown_to_html(
            timing + "\n" + trajectory,
            fence_renderers={"dragowing-figure": self.dra.figure_fence_html})
        images = re.findall(r'data:image/svg\+xml;base64,([^"]+)"', html)
        self.assertEqual(len(images), 2)
        for encoded in images:
            svg = ET.fromstring(base64.b64decode(encoded, validate=True))
            self.assertTrue(svg.tag.endswith("svg"))
        self.assertNotIn("<script", html)

    def test_underresolved_launch_is_not_physical_failure(self):
        # This spring has 10% more energy than the release threshold.
        inputs = dict(gravity=8.0, spring_k=35.2)
        reference = analytic_launch(30.0, **inputs)
        self.assertTrue(all(reference[key] > 0.0 for key in METRICS))
        for dt in (0.27, 0.2):
            with self.subTest(dt=dt):
                self.assertLess(dt * math.sqrt(inputs["spring_k"]), 2.0)
                with self.assertRaisesRegex(ValueError, "dt cannot resolve positive-speed release"):
                    self.ffss.simulate_spring_launch(30.0, dt=dt, **inputs)
        observed = self.ffss.simulate_spring_launch(30.0, dt=STEPS[-1], **inputs)
        results = acceptance(reference, observed)
        self.assertTrue(all(value is True for value in results.values()), results)

    def test_no_successful_launch(self):
        angle, gravity, compression = 30.0, 8.0, 0.25
        threshold = 2.0 * gravity * math.sin(math.radians(angle)) / compression
        for k in (threshold / 4, threshold * 0.75, threshold):
            inputs = dict(gravity=gravity, compression_m=compression, spring_k=k)
            with self.subTest(k=k):
                reference = analytic_launch(angle, **inputs)
                self.assertTrue(all(reference[key] == 0.0 for key in METRICS))
                with self.assertRaises(ValueError):
                    self.ffss.simulate_spring_launch(angle, **inputs)


if __name__ == "__main__":
    unittest.main()
