"""Independent SSIS/FFSS model contracts on a common observation grid.

An explicit exam-provider checkout is required in the native CI lane.
Closed form, linearized, steady-state and invariant-only references are
deliberately distinguished; self-convergence is not an analytic oracle.
"""
import importlib
import inspect
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

from ssislib import load_vendored
from ssislib.exam_science_catalog import (ac_rlc_resonance, acoustic_pipe_resonance,
                                          diffraction_grating_orders, fabry_perot_etalon,
                                          planck_blackbody_radiation, solve_exam_reference)
from ssislib.waveform_compare import compare_waveforms

_cli = load_vendored("ssis_cli_args", "vendor/cli_args.py")
_conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
_metrics = load_vendored("ssis_saka_metrics", "vendor/saka_metrics.py")

SAMPLES = 17
LEVELS = (512, 1024, 2048, 4096)
# Explicit field lists: intersection of keys would silently accept missing data.
# model, reference, numerical entry, observed fields, integration order
EXACT = (
    ("two_body_spring", "two_body_spring_state", "simulate_two_body_spring",
     "x1_m x2_m v1_mps v2_mps extension_m total_energy_j", 2),
    ("conductor_rail", "conductor_rail_capacitor", "simulate_conductor_rail_capacitor",
     "velocity_mps charge_c current_a kinetic_energy_j capacitor_energy_j joule_heat_j", 4),
    ("michaelis_menten", "michaelis_menten_state", "simulate_michaelis_menten",
     "substrate product rate", 4),
    ("rlc_circuit", "rlc_natural_response", "simulate_rlc_circuit",
     "charge_c current_a capacitor_energy_j inductor_energy_j dissipated_energy_j emf_work_j", 4),
    ("viscous_projectile", "viscous_projectile_state", "simulate_viscous_projectile",
     "x_m y_m vx_mps vy_mps kinetic_energy_j potential_energy_j drag_dissipated_j", 4),
    ("consecutive_reaction", "consecutive_reaction_state", "simulate_consecutive_reaction",
     "a b c", 4),
    ("logistic_growth", "logistic_growth_state", "simulate_logistic_growth",
     "population growth_rate", 4),
    ("charged_particle_em", "charged_particle_cyclotron_drift", "simulate_charged_particle_em",
     "x_m y_m z_m vx_mps vy_mps vz_mps kinetic_energy_j electric_work_j", 4),
    ("two_body_thermal", "two_body_thermal_state", "simulate_two_body_thermal",
     "t1_k t2_k entropy_production_j_per_k", 4),
    ("coupled_modes", "coupled_modes_state", "simulate_coupled_modes",
     "x1_m x2_m v1_mps v2_mps total_energy_j", 2),
    ("mutual_inductance", "mutual_inductance_lc_state", "simulate_mutual_inductance_lc",
     "q1_c q2_c i1_a i2_a total_energy_j", 4),
    ("atmospheric_profile", "atmospheric_pressure_profile", "simulate_atmospheric_profile",
     "temperature_k pressure_pa density_kg_per_m3", 4),
    ("reversible_reaction", "reversible_reaction_state", "simulate_reversible_reaction",
     "a b", 4),
)
LIMITED = ("adiabatic_piston", "cart_pendulum", "damped_driven_oscillator",
           "kepler_orbit", "predator_prey", "sir_epidemic")

# Same physical diagnostics as FFSS's own model tests. Separate units and
# roundoff allowances; Verlet energy bounds account for the selected grid.
ENERGY_J = {"max_energy_error_j": 1e-6}
MASS = {"max_mass_error": 1e-12}
CONSERVATION = {
    "two_body_spring": {"max_energy_error_j": 1e-4, "max_momentum_error_kg_mps": 1e-11},
    "conductor_rail": ENERGY_J,
    "adiabatic_piston": {"max_energy_error_j": 1e-4},
    "michaelis_menten": MASS,
    "cart_pendulum": {**ENERGY_J, "max_momentum_error_kg_mps": 1e-6},
    "rlc_circuit": ENERGY_J,
    "viscous_projectile": ENERGY_J,
    "consecutive_reaction": MASS,
    "logistic_growth": {},
    "damped_driven_oscillator": ENERGY_J,
    "charged_particle_em": ENERGY_J,
    "kepler_orbit": {"max_energy_error_j_per_kg": 1e-5,
                     "max_angular_momentum_error_m2_s": 1e-11},
    "predator_prey": {"max_invariant_error": 1e-7},
    "two_body_thermal": {"max_energy_error_j": 3e-9},
    "coupled_modes": {"max_energy_error_j": 3e-4},
    "mutual_inductance": ENERGY_J,
    "atmospheric_profile": {"max_hydrostatic_error_pa": 1e-6},
    "reversible_reaction": MASS,
    "sir_epidemic": {"max_population_error": 1e-10, "max_invariant_error": 1e-6},
}
SHARED_RK4_CONSERVATION = {
    "rl_transient": ENERGY_J,
    "henry_partition": MASS,
    "two_stage_rc": {"max_energy_error_j": 1e-10},
}



def check(facts, expected):
    verdicts = _conditions.compare_conditions(
        facts, {name: {"col": col, "op": op, "value": value}
                for name, (col, op, value) in expected.items()})
    if not all(value is True for value in verdicts.values()):
        raise AssertionError((facts, verdicts))


def series_error(reference, observed):
    """A unit-preserving, complete matched series; no truncation/imputation."""
    # The canonical waveform comparison already rejects empty, unequal,
    # missing and nonfinite samples; an additional distribution summary
    # computes unrelated quantiles and statistics for every comparison.
    return compare_waveforms(reference, observed)["max_abs_diff"]


def exam_git(root, *args):
    return _cli.run_command(
        _cli.Command(["git", "-C", str(root), *args]), check=True,
        timeout=10, max_output_bytes=200_000).stdout


def verify_exam_checkout(root, expected_sha=None):
    """Prove the staged source bytes belong to the selected FFSS revision."""
    sha = exam_git(root, "rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("missing exam provider checkout identity")
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"exam provider SHA mismatch: expected {expected_sha}, got {sha}")

    # Git's committed tree, not the sparse worktree, defines the expected
    # files. Include support modules and specialized simulations as well as
    # every generalized exam wave.
    core = {"__init__.py", "simulation_inputs.py", "rk4.py", "observation_axis.py",
            "generalized_exam_suite.py", "generalized_exam_engine.py"}
    blobs = {}
    for entry in exam_git(root, "ls-tree", "-rz", sha, "fluidlib").split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        name = Path(path).name
        if Path(path).parent != Path("fluidlib"):
            continue
        if name in core or (name.endswith(".py") and
                            (name.startswith("generalized_exam_") or name.endswith("_sim.py"))):
            mode, kind, blob = meta.split()
            if kind != "blob" or mode not in ("100644", "100755"):
                raise ValueError(f"not a regular provider source: {path}")
            blobs[path] = blob
    required = {f"fluidlib/{name}" for name in core}
    if missing := required - blobs.keys():
        raise ValueError(f"missing from exam provider commit: {sorted(missing)}")
    paths = sorted(blobs)
    for path in paths:
        if not (root / path).is_file() or (root / path).is_symlink():
            raise ValueError(f"missing or nonregular sparse checkout source: {path}")
    hashes = exam_git(root, "hash-object", "--no-filters", "--", *paths).splitlines()
    for path, actual in zip(paths, hashes, strict=True):
        if actual != blobs[path]:
            raise ValueError(f"exam provider source differs from pinned blob: {path}")
    names = sorted(Path(path).stem for path in paths
                   if path.startswith("fluidlib/generalized_exam_wave_"))
    actual_names = sorted(path.stem for path in (root / "fluidlib").glob("generalized_exam_wave_*.py"))
    if actual_names != names:
        raise ValueError("unexpected exam wave source outside pinned tree")
    return sha, names


class ExamProvider:
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("SSIS_EXAM_PROVIDER_ROOT")
        if not value:
            raise unittest.SkipTest("explicit exam provider not staged")
        cls.root = Path(value).resolve(strict=True)
        cls.sha, cls.wave_names = verify_exam_checkout(
            cls.root, os.environ.get("SSIS_EXAM_PROVIDER_SHA"))
        print(f"FFSS exam provider {cls.sha}")
        # Load the actual package so shared relative imports use this same
        # staged checkout. No process search-path changes or module aliases.
        cls.package = _cli.load_vendored(
            "ssis_exam_fluidlib", cls.root / "fluidlib/__init__.py")

    def generalized(self, system_id, **payload):
        # The generalized module has native absolute imports. Reuse the actual
        # staged FFSS dispatcher and the existing bounded CLI provider.
        code = (
            "import json, sys; "
            "from fluidlib.generalized_exam_suite import simulate_exam_system; "
            "print(json.dumps(simulate_exam_system(sys.argv[1], "
            "**json.loads(sys.argv[2])), allow_nan=False))"
        )
        return self.provider_json(code, system_id, json.dumps(payload))

    def provider_json(self, code, *args):
        run = _cli.run_command(
            _cli.Command([sys.executable, "-E", "-S", "-B", "-c", code, *args]),
            cwd=self.root, check=True, timeout=30, max_output_bytes=2_000_000)
        return json.loads(run.stdout)


class ExamScienceCrossRepo(ExamProvider, unittest.TestCase):
    def test_magnetic_braking_integrated_relaxation(self):
        from ssislib.math_primitives import balance_residual, integrated_relaxation_weights

        mass, field, length, resistance = 0.2, 0.8, 0.5, 0.4
        gravity, slope = 9.80665, 30.0
        acceleration = gravity * math.sin(math.radians(slope))
        tau = mass * resistance / (field * length)**2
        terminal = acceleration * tau
        run = self.generalized("magnetic_rail_braking_sim", steps=1024, duration_s=2.,
                               sample_count=SAMPLES, mass_kg=mass, magnetic_field_t=field,
                               length_m=length, resistance_ohm=resistance,
                               gravity_mps2=gravity, incline_deg=slope)
        self.assertEqual(len(run["samples"]), SAMPLES)
        for i, row in enumerate(run["samples"]):
            t = 2. * i / (SAMPLES - 1)
            self.assertAlmostEqual(row["time_s"], t, delta=1e-12)
            rise, ramp = integrated_relaxation_weights(t / tau)
            self.assertAlmostEqual(row["speed_mps"], terminal * rise, delta=1e-10)
            self.assertAlmostEqual(row["distance_m"], terminal * tau * ramp, delta=1e-10)
            work = mass * acceleration * row["distance_m"]
            kinetic = 0.5 * mass * row["speed_mps"]**2
            residual = balance_residual(0., kinetic, work, -row["joule_heat_j"])
            self.assertAlmostEqual(residual, 0., delta=1e-10)

    def simulator(self, model, entry=None):
        path = self.root / "fluidlib" / f"{model}_sim.py"
        module = importlib.import_module(f"{self.package.__name__}.{model}_sim")
        self.assertEqual(Path(module.__file__).resolve(), path.resolve())
        return getattr(module, entry or f"simulate_{model}")

    def reference(self, model, entry):
        return getattr(importlib.import_module(f"ssislib.{model}_reference"), entry)

    def runs(self, simulator, fields, options=None, duration=None, axis="time_s",
             levels=LEVELS):
        options = dict(options or {})
        arg = "max_altitude_m" if axis == "altitude_m" else "duration_s"
        end = (inspect.signature(simulator).parameters[arg].default
               if duration is None else duration)
        runs = []
        for steps in levels:
            run = simulator(**{arg: end}, steps=steps, sample_count=SAMPLES, **options)
            rows = run["samples"]
            self.assertEqual(run["steps"], steps)
            self.assertEqual(len(rows), SAMPLES)
            for index, row in enumerate(rows):
                with self.subTest(steps=steps, index=index):
                    self.assertAlmostEqual(row[axis], end * index / (SAMPLES - 1),
                                           delta=max(1.0, abs(end)) * 1e-12)
                    for key in fields:
                        self.assertTrue(math.isfinite(row[key]), (key, row))
                if index:
                    self.assertGreater(row[axis], rows[index - 1][axis])
            for key in fields:
                self.assertAlmostEqual(run[key], rows[-1][key],
                                       delta=1e-12 * max(1.0, abs(run[key])))
            runs.append(run)
        # Preserve and gate the numerical method's reported conservation
        # diagnostics separately from trajectory agreement.
        finest = runs[-1]
        model = Path(inspect.getfile(simulator)).stem.removesuffix("_sim")
        bounds = (CONSERVATION | SHARED_RK4_CONSERVATION)[model]
        if bounds:
            checks = {f"{key}:{op}": (key, op, bound)
                      for key, limit in bounds.items()
                      for op, bound in ((">=", 0.), ("<=", limit))}
            check(finest, checks)
        return runs, end

    def trajectory(self, runs, reference_rows, fields, order, *, tolerance=None,
                   scales=None):
        # Normalise each field independently, in its own units; absolute
        # scale floor is explicit. Small-signal cases provide their own scales.
        tolerance = tolerance if tolerance is not None else (5e-4 if order == 2 else 2e-7)
        for key in fields:
            expected = [r[key] for r in reference_rows]
            scale = (scales or {}).get(key, max(1.0, max(map(abs, expected))))
            errors = []
            for run in runs:
                observed = [r[key] for r in run["samples"]]
                self.assertAlmostEqual(expected[0], observed[0],
                                       delta=1e-10 * max(1.0, scale), msg=key)
                errors.append(series_error(expected, observed) / scale)
            with self.subTest(field=key):
                self.assertLessEqual(errors[-1], tolerance, (key, errors))
                # This checks error against the analytic solution, including
                # roundoff floors. The order check is for exact trajectories;
                # model approximation errors are handled independently.
                if order is not None:
                    ratio = 2.5 if order == 2 else 6.0
                    for a, b in zip(errors, errors[1:]):
                        self.assertLessEqual(b, a / ratio + 1e-9, (key, errors))

    def self_convergence(self, runs, fields, order):
        ratio = 2.5 if order == 2 else 6.0
        for key in fields:
            values = [[r[key] for r in run["samples"]] for run in runs]
            scale = max(1.0, max(map(abs, values[-1])))
            deltas = [series_error(a, b) / scale for a, b in zip(values, values[1:])]
            for a, b in zip(deltas, deltas[1:]):
                self.assertLessEqual(b, a / ratio + 1e-9, (key, deltas))
            self.assertLessEqual(deltas[-1], 5e-4 if order == 2 else 2e-7, (key, deltas))

    def test_exact_trajectories(self):
        self.assertEqual(len(EXACT) + len(LIMITED), 19)
        self.assertEqual(set(CONSERVATION), {row[0] for row in EXACT} | set(LIMITED))
        variants = {
            "conductor_rail": ({"v0_mps": 0.0}, {"v0_mps": 2.0, "resistance_ohm": 3.0}),
            "rlc_circuit": ({"resistance_ohm": 1.0, "emf_v": 2.0, "i0_a": 0.5},
                            {"resistance_ohm": 8.0}, {"resistance_ohm": 0.0}),
            "consecutive_reaction": ({"k1": 0.3, "k2": 0.3},),
            "atmospheric_profile": ({"lapse_rate_k_per_m": 0.0},),
            "mutual_inductance": ({"mutual_m_h": 0.0},),
            "coupled_modes": ({"coupling_k": 0.0},),
            "charged_particle_em": ({"bz_tesla": 1e-20}, {"bz_tesla": -1e-20}),
            "reversible_reaction": ({"a0": 0.0, "b0": 1.0},),
        }
        for model, ref_name, sim_name, keys, order in EXACT:
            fields = keys.split()
            axis = "altitude_m" if model == "atmospheric_profile" else "time_s"
            ref = self.reference(model, ref_name)
            sim = self.simulator(model, sim_name)
            for options in ({}, *variants.get(model, ())):
                with self.subTest(model=model, options=options):
                    runs, end = self.runs(sim, fields, options, axis=axis)
                    reference_rows = [ref(end * i / (SAMPLES - 1), **options)
                                      for i in range(SAMPLES)]
                    self.trajectory(runs, reference_rows, fields, order)

    def test_mutual_inductance_fast_quarter_period(self):
        sim = self.simulator("mutual_inductance", "simulate_mutual_inductance_lc")
        ref = self.reference("mutual_inductance", "mutual_inductance_lc_state")
        fields = "q1_c q2_c i1_a i2_a total_energy_j".split()
        for inductance in (1., 1.5):
            mutual = math.nextafter(inductance, 0.)
            options = dict(inductance_h=inductance, mutual_m_h=mutual, capacitance_f=0.25)
            end = math.pi * math.sqrt((inductance - mutual) * 0.25) / 2
            runs, _ = self.runs(sim, fields, options, duration=end, levels=(128, 256, 512))
            rows = [ref(end * i / (SAMPLES - 1), **options) for i in range(SAMPLES)]
            self.trajectory(runs, rows, fields, 4, tolerance=1e-10)
            for row in rows:
                self.assertAlmostEqual(row["total_energy_j"], 8., delta=1e-13)

    def test_shared_rk4_rl_and_henry_analytic_trajectories(self):
        cases = (
            ("rl_transient", "rl_transient_state",
             "current_a inductor_energy_j joule_heat_j emf_work_j",
             ({}, {"i0_a": -1.2}, {"emf_v": -6.0, "i0_a": 0.5})),
            ("henry_partition", "henry_partition_state", "c_gas c_liq",
             ({}, {"c_gas_0": 0.0, "c_liq_0": 2.0},
              {"vol_gas_l": 1.5, "vol_liq_l": 2.0, "henry_h": 0.8})),
        )
        for model, reference_name, keys, variants in cases:
            simulator = self.simulator(model)
            reference = self.reference(model, reference_name)
            fields = keys.split()
            for options in variants:
                with self.subTest(model=model, options=options):
                    runs, end = self.runs(simulator, fields, options,
                                          levels=(32, 64, 128, 256))
                    expected = [reference(end * i / (SAMPLES - 1), **options)
                                for i in range(SAMPLES)]
                    self.trajectory(runs, expected, fields, 4)
                    zero = simulator(duration_s=0.0, steps=4, sample_count=5, **options)
                    for row in zero["samples"]:
                        for key in fields:
                            self.assertAlmostEqual(row[key], expected[0][key], places=13)
            if model == "henry_partition":
                # The old one-step result conserved total mass while producing
                # negative concentrations. Conservation cannot waive this limit.
                with self.assertRaisesRegex(ValueError, "physical-stage limit"):
                    simulator(duration_s=10.0, steps=1)

    def test_shared_rk4_two_stage_rc_exact_decay_modes(self):
        simulator = self.simulator("two_stage_rc")
        reference = self.reference("two_stage_rc", "two_stage_rc_poles")
        params = {"r1_ohm": 1000.0, "r2_ohm": 1000.0,
                  "c1_f": 1e-6, "c2_f": 1e-6, "v_in": 0.0}
        poles = reference(**params)
        gamma = 1.0 / (params["r2_ohm"] * params["c2_f"])
        fields = "v1_v v2_v joule_heat_j input_work_j".split()
        for name in ("rate_slow_per_s", "rate_fast_per_s"):
            rate = poles[name]
            # With zero drive and an eigenvector initial condition, both
            # capacitor voltages are exact exponentials. The fast mode has
            # opposite signed voltages, which are valid physical inputs.
            v2 = 0.5
            v1 = (1.0 - rate / gamma) * v2
            initial_energy = 0.5 * (params["c1_f"] * v1**2
                                    + params["c2_f"] * v2**2)
            with self.subTest(mode=name):
                runs, end = self.runs(
                    simulator, fields, {**params, "v1_0": v1, "v2_0": v2},
                    duration=4.0 / rate, levels=(64, 128, 256, 512))
                expected = []
                for index in range(SAMPLES):
                    t = end * index / (SAMPLES - 1)
                    decay = math.exp(-rate * t)
                    expected.append({
                        "v1_v": v1 * decay, "v2_v": v2 * decay,
                        "joule_heat_j": -initial_energy * math.expm1(-2.0 * rate * t),
                        "input_work_j": 0.0,
                    })
                self.trajectory(runs, expected, fields, 4,
                                scales={"joule_heat_j": initial_energy})
                self.assertAlmostEqual(runs[-1]["capacitor_energy_j"],
                                       initial_energy * math.exp(-2.0 * rate * end),
                                       delta=initial_energy * 2e-7)

    def test_adiabatic_piston_linearized_and_nonlinear(self):
        sim = self.simulator("adiabatic_piston")
        ref = self.reference("adiabatic_piston", "adiabatic_piston_small_oscillation")()
        fields = "x_m v_mps pressure_pa".split()
        runs, _ = self.runs(sim, fields)
        self.assertEqual(runs[0]["samples"][0]["x_m"], 0.26)
        self.assertEqual(runs[0]["samples"][0]["v_mps"], 0.0)
        self.self_convergence(runs, fields, 2)
        for row in runs[-1]["samples"]:
            self.assertAlmostEqual(row["pressure_pa"], 1e5 * (0.25 / row["x_m"])**1.4,
                                   delta=1e-7)
        # Small-displacement harmonic reference only, not the nonlinear path.
        omega = ref["omega_rad_s"]
        amplitude = 0.25e-4
        runs, end = self.runs(sim, fields, {"x_init_m": 0.25 + amplitude},
                              duration=ref["period_s"])
        expected = [{"x_m": 0.25 + amplitude * math.cos(omega * end * i / 16),
                     "v_mps": -amplitude * omega * math.sin(omega * end * i / 16)}
                    for i in range(SAMPLES)]
        self.trajectory(runs, expected, ("x_m", "v_mps"), None, tolerance=8e-4,
                        scales={"x_m": amplitude, "v_mps": amplitude * omega})

    def test_cart_pendulum_linearized_and_nonlinear(self):
        sim = self.simulator("cart_pendulum")
        ref = self.reference("cart_pendulum", "cart_pendulum_small_oscillation")()
        fields = "x_cart_m v_cart_mps theta_rad omega_rad_s".split()
        runs, _ = self.runs(sim, fields)
        self.assertEqual([runs[0]["samples"][0][k] for k in fields], [0., 0., .4, 0.])
        self.self_convergence(runs, fields, 4)
        amplitude, omega = 1e-3, ref["omega_rad_s"]
        runs, end = self.runs(sim, fields, {"theta_0_rad": amplitude},
                              duration=ref["period_s"])
        expected = []
        for i in range(SAMPLES):
            theta = amplitude * math.cos(omega * end * i / 16)
            vel = -amplitude * omega * math.sin(omega * end * i / 16)
            expected.append({"theta_rad": theta, "omega_rad_s": vel,
                             "x_cart_m": -.8 / 3 * (theta - amplitude),
                             "v_cart_mps": -.8 / 3 * vel})
        self.trajectory(runs, expected, fields, None, tolerance=1e-4,
                        scales={"theta_rad": amplitude, "omega_rad_s": amplitude * omega,
                                "x_cart_m": amplitude * .8 / 3,
                                "v_cart_mps": amplitude * omega * .8 / 3})

    def test_driven_oscillator_steady_and_transient(self):
        sim = self.simulator("damped_driven_oscillator")
        parameters = {"stiffness_newtons_per_meter": 16.0,
                      "damping_newtons_times_seconds_per_meter": 0.4}
        ref = self.reference("damped_driven_oscillator", "damped_driven_oscillator_steady")(**parameters)
        fields = ("x_m", "v_mps")
        runs, _ = self.runs(sim, fields, parameters)
        self.assertEqual([runs[0]["samples"][0][k] for k in fields], [0., 0.])
        self.self_convergence(runs, fields, 4)
        amp, phase, omega = ref["amplitude_m"], ref["phase_lag_rad"], 4.0
        runs, end = self.runs(sim, fields, {**parameters, "x0_m": amp * math.cos(phase),
                                             "v0_mps": amp * omega * math.sin(phase)})
        expected = [{"x_m": amp * math.cos(omega * end * i / 16 - phase),
                     "v_mps": -amp * omega * math.sin(omega * end * i / 16 - phase)}
                    for i in range(SAMPLES)]
        self.trajectory(runs, expected, fields, 4)

    def test_kepler_elements_and_circular_trajectory(self):
        sim = self.simulator("kepler_orbit")
        ref = self.reference("kepler_orbit", "kepler_orbit_elements")
        fields = "x_m y_m vx_mps vy_mps radius_m".split()
        runs, _ = self.runs(sim, fields)
        self.assertEqual([runs[0]["samples"][0][k] for k in fields], [1., 0., 0., 1.2, 1.])
        self.self_convergence(runs, fields, 2)
        elements = ref()
        for row in runs[-1]["samples"]:
            for key in ("specific_energy_j_per_kg", "specific_angular_momentum_m2_s"):
                self.assertAlmostEqual(row[key], elements[key], delta=1e-4)
            self.assertGreaterEqual(row["radius_m"], elements["r_periapsis_m"] - 1e-4)
            self.assertLessEqual(row["radius_m"], elements["r_apoapsis_m"] + 1e-4)
        circular = ref(v_perp0_mps=1.)
        omega = 2 * math.pi / circular["period_s"]
        runs, end = self.runs(sim, fields, {"v_perp0_mps": 1.},
                              duration=circular["period_s"])
        expected = []
        for i in range(SAMPLES):
            angle = omega * end * i / 16
            expected.append({"x_m": math.cos(angle), "y_m": math.sin(angle),
                             "vx_mps": -math.sin(angle), "vy_mps": math.cos(angle),
                             "radius_m": 1.})
        self.trajectory(runs, expected, fields, 2)

    def test_predator_prey_equilibrium_and_nonlinear(self):
        sim = self.simulator("predator_prey")
        ref = self.reference("predator_prey", "predator_prey_invariant")()
        fields = ("prey", "predator")
        runs, _ = self.runs(sim, fields)
        self.assertEqual([runs[0]["samples"][0][k] for k in fields], [20., 5.])
        self.self_convergence(runs, fields, 4)
        for row in runs[-1]["samples"]:
            self.assertAlmostEqual(row["invariant_v"], ref["invariant_v"], delta=1e-7)
        equilibrium = {"prey": ref["prey_eq"], "predator": ref["predator_eq"]}
        runs, _ = self.runs(sim, fields, {"prey0": equilibrium["prey"],
                                        "predator0": equilibrium["predator"]})
        self.trajectory(runs, [equilibrium] * SAMPLES, fields, 4)
        # Linearized oscillations around equilibrium: explicitly small amplitude.
        x, y = equilibrium["prey"], equilibrium["predator"]
        amp = x * 1e-4
        omega = ref["small_osc_omega_rad_s"]
        ay = .075 * y * amp / omega
        runs, end = self.runs(sim, fields, {"prey0": x + amp, "predator0": y},
                              duration=ref["small_osc_period_s"])
        expected = [{"prey": x + amp * math.cos(omega * end * i / 16),
                     "predator": y + ay * math.sin(omega * end * i / 16)}
                    for i in range(SAMPLES)]
        self.trajectory(runs, expected, fields, None, tolerance=1e-3,
                        scales={"prey": amp, "predator": ay})

    def test_sir_invariant_peak_and_time_convergence(self):
        sim = self.simulator("sir_epidemic")
        ref = self.reference("sir_epidemic", "sir_epidemic_thresholds")
        fields = ("susceptible", "infected", "recovered")
        for options in ({}, {"beta": .05}):
            with self.subTest(options=options):
                theory = ref(**options)
                runs, _ = self.runs(sim, fields, options)
                self.assertEqual([runs[0]["samples"][0][k] for k in fields], [990., 10., 0.])
                self.self_convergence(runs, fields, 4)
                for row in runs[-1]["samples"]:
                    s = row["susceptible"]
                    self.assertGreater(s, 0.)
                    infected = theory["invariant_c"] - s + theory["s_peak_threshold"] * math.log(s)
                    self.assertAlmostEqual(row["infected"], infected, delta=1e-5)
                    self.assertAlmostEqual(row["recovered"], 1000. - s - infected, delta=1e-5)
                if theory["s_peak_threshold"] < 990.:
                    self.assertLess(runs[-1]["susceptible"], theory["s_peak_threshold"])
                self.assertAlmostEqual(runs[-1]["peak_infected"], theory["peak_infected"], delta=.05)

    def test_bouncing_ball_rest_matches_closed_form(self):
        options = dict(height_m=0.125, g_mps2=1.0, restitution=0.0)
        reference = self.reference("bouncing_ball", "bouncing_ball_totals")(**options)
        simulate = self.simulator("bouncing_ball")
        for steps in (7, 8):
            with self.subTest(steps=steps):
                observed = simulate(duration_s=2.0, steps=steps, sample_count=steps + 1, **options)
                rest = [sample for sample in observed["samples"]
                        if sample["time_s"] >= reference["total_stopping_time_s"]]
                self.assertTrue(rest)
                self.assertTrue(all(s["height_m"] == s["velocity_mps"] == 0.0 for s in rest))
                self.assertEqual(observed["bounce_count"], 1)
                self.assertAlmostEqual(observed["dissipated_energy_j"],
                                       0.5 * reference["first_impact_speed_mps"] ** 2)


    def test_fabry_perot_sampled_fwhm_and_fsr(self):
        boundary = 1.0 / (3.0 + 2.0 * math.sqrt(2.0))
        for angle in (0.0, 60.0):
            wavelength, index = 5e-7, 1.5
            period = wavelength / (2 * index * math.cos(math.radians(angle)))
            d = 4 * period
            for reflectivity in (0.0, 0.1, boundary, 0.2, 0.5, 0.9, 0.99):
                options = dict(reflectivity=reflectivity, refractive_index=index,
                               wavelength_m=wavelength, incidence_deg=angle)
                ref = fabry_perot_etalon(cavity_spacing_m=d, **options)
                previous_bound = math.inf
                for steps in (256, 1024, 4096):
                    with self.subTest(angle=angle, reflectivity=reflectivity, steps=steps):
                        payload = dict(options, d0_m=3.5 * period, duration_s=2 * period,
                                       steps=steps, sample_count=steps + 1)
                        result = self.generalized("fabry_perot_phase_sweep", **payload)
                        rows = result["samples"]
                        self.assertEqual(len(rows), steps + 1)
                        spacing = [row["cavity_spacing_m"] for row in rows]
                        trans = [row["transmission"] for row in rows]
                        expected = [fabry_perot_etalon(cavity_spacing_m=s, **options)["transmission"] for s in spacing]
                        check({"series_error": series_error(expected, trans),
                               "conservation": result["max_conservation_error"]},
                              {"series": ("series_error", "<=", 1e-10),
                               "balance": ("conservation", "<=", 1e-12)})
                        grid_step = 2 * period / steps
                        for i, row in enumerate(rows):
                            self.assertAlmostEqual(spacing[i] / period, 3.5 + 2 * i / steps, places=12)
                            self.assertAlmostEqual(row["transmission"] + row["reflectance"], 1.0, places=12)
                        if reflectivity == 0.0:
                            self.assertEqual(min(trans), 1.0)
                            self.assertEqual(ref["half_maximum_defined"], 0.0)
                            self.assertNotIn("finesse_exact", ref)
                            continue  # A flat trace has no measurable peak spacing.
                        first = max(range(steps // 2 + 1), key=trans.__getitem__)
                        second = max(range(steps // 2, steps + 1), key=trans.__getitem__)
                        self.assertEqual((first, second), (steps // 4, 3 * steps // 4))
                        observed_period = spacing[second] - spacing[first]
                        observed_fsr = 299792458.0 * observed_period / (wavelength * d)
                        check({"fsr_error": abs(observed_fsr / ref["free_spectral_range_hz"] - 1)},
                              {"fsr": ("fsr_error", "<=", 1e-12)})
                        if not ref["half_maximum_defined"]:
                            self.assertGreater(min(trans), 0.5)
                            self.assertNotIn("finesse_exact", ref)
                            continue
                        if reflectivity == boundary:
                            # The two neighboring minima touch 0.5; roundoff
                            # must not turn this tangent case into missing data.
                            self.assertAlmostEqual(trans[0], 0.5, places=12)
                            self.assertAlmostEqual(trans[steps // 2], 0.5, places=12)
                            self.assertAlmostEqual(ref["finesse_exact"], 1.0, places=12)
                            continue
                        # Infer brackets only from observed samples; do not
                        # evaluate the analytic inverse to locate crossings.
                        left = next(i for i in range(first - 1, -1, -1) if trans[i] <= 0.5)
                        right = next(i for i in range(first + 1, steps // 2 + 1) if trans[i] <= 0.5)
                        lo = spacing[right - 1] - spacing[left + 1]
                        hi = spacing[right] - spacing[left]
                        exact_width = ref["fwhm_spacing_m"]
                        allowance = 1e-12 * period
                        check({"lower_gap": exact_width - lo, "upper_gap": hi - exact_width,
                               "bracket": (hi - lo) / grid_step,
                               "approx_error": ref["finesse_approx"] - ref["finesse_exact"]},
                              {"lower": ("lower_gap", ">=", -allowance),
                               "upper": ("upper_gap", ">=", -allowance),
                               "resolution": ("bracket", "<=", 2.00000001),
                               "approximation": ("approx_error", ">", 0)})
                        self.assertLess(hi - lo, previous_bound)
                        previous_bound = hi - lo
                        if steps == 4096:
                            measured_finesse = observed_period / ((lo + hi) / 2)
                            self.assertLess(abs(measured_finesse / ref["finesse_exact"] - 1), 0.18)
                            if reflectivity == 0.2:
                                self.assertGreater(abs(measured_finesse - ref["finesse_approx"]), 0.3)


    def test_fabry_perot_off_grid_absolute_half_maximum(self):
        # Do not align resonances or valleys with sample indices. In
        # particular, a missed half-peak is not an undefined analytic width.
        boundary = 1.0 / (3.0 + 2.0 * math.sqrt(2.0))
        for angle in (0.0, 60.0):
            wavelength, index = 5e-7, 1.5
            period = wavelength / (2 * index * math.cos(math.radians(angle)))
            d = 4 * period
            for reflectivity in (0.1, boundary, 0.2, 0.99, 0.999):
                options = dict(reflectivity=reflectivity, refractive_index=index,
                               wavelength_m=wavelength, incidence_deg=angle)
                ref = fabry_perot_etalon(cavity_spacing_m=d, **options)
                for steps in (128, 1024, 8192):
                    with self.subTest(angle=angle, reflectivity=reflectivity, steps=steps):
                        span = 2.03125 * period
                        result = self.generalized("fabry_perot_phase_sweep", **options,
                                                  d0_m=(3.5 + 1 / 700) * period,
                                                  duration_s=span, steps=steps,
                                                  sample_count=steps + 1)
                        rows = result["samples"]
                        self.assertEqual(len(rows), steps + 1)
                        x = [row["cavity_spacing_m"] for row in rows]
                        t = [row["transmission"] for row in rows]
                        h = span / steps
                        self.assertEqual(result["peak_transmission"], max(t))
                        self.assertEqual(result["min_transmission"], min(t))
                        expected = [fabry_perot_etalon(cavity_spacing_m=v, **options)["transmission"]
                                    for v in x]
                        check({"wave": series_error(expected, t),
                               "balance": max(abs(row["transmission"] + row["reflectance"] - 1)
                                              for row in rows)},
                              {"agreement": ("wave", "<=", 1e-10),
                               "conservation": ("balance", "<=", 1e-12)})
                        # Locate the two local maxima from observations alone.
                        peaks = [i for i in range(1, steps) if t[i-1] < t[i] > t[i+1]]
                        self.assertEqual(len(peaks), 2)
                        observed_period = x[peaks[1]] - x[peaks[0]]
                        observed_fsr = 299792458.0 * observed_period / (wavelength * d)
                        check({"fsr_error": abs(observed_fsr / ref["free_spectral_range_hz"] - 1),
                               "period_error": abs(observed_period / ref["spacing_period_m"] - 1)},
                              {"fsr": ("fsr_error", "<=", h / period + 1e-12),
                               "period": ("period_error", "<=", h / period + 1e-12)})
                        # The two positive-width crossings need two samples
                        # surrounding a peak above the *absolute* level 0.5.
                        # At the tangent boundary off-grid valleys do not
                        # touch 0.5 even though the analytic width is defined.
                        if reflectivity <= boundary:
                            self.assertGreater(min(t), 0.5)
                            self.assertEqual(bool(ref["half_maximum_defined"]),
                                             reflectivity == boundary)
                            self.assertEqual("fwhm_spacing_m" in ref, reflectivity == boundary)
                            continue
                        self.assertTrue(ref["half_maximum_defined"])
                        if reflectivity == 0.999 and steps <= 1024:
                            self.assertLess(max(t), 0.5)
                            continue  # unresolved, not physically undefined
                        if reflectivity == 0.99 and steps == 128:
                            self.assertLess(max(t), 0.5)
                            continue
                        for peak in peaks:
                            self.assertGreater(t[peak], 0.5)
                            left = next(i for i in range(peak - 1, -1, -1) if t[i] <= 0.5)
                            right = next(i for i in range(peak + 1, steps + 1) if t[i] <= 0.5)
                            lo = x[right - 1] - x[left + 1]
                            hi = x[right] - x[left]
                            width = ref["fwhm_spacing_m"]
                            eps = 1e-12 * period
                            check({"lower_error": width - lo, "upper_error": hi - width,
                                   "bracket_steps": (hi - lo) / h},
                                  {"lower": ("lower_error", ">=", -eps),
                                   "upper": ("upper_error", ">=", -eps),
                                   "resolution": ("bracket_steps", "<=", 2.00000001)})


    def test_planck_spectrum_pointwise_units_peak_and_band(self):
        # FFSS observes spectral exitance, SSIS spectral radiance. The
        # Lambertian hemispherical conversion is pi, not equality of units.
        for temperature in (3000.0, 5778.0):
            ref = planck_blackbody_radiation(temperature_k=temperature)
            errors = []
            for steps in (256, 1024, 4096):
                with self.subTest(temperature=temperature, steps=steps):
                    span, start = 9.9e-6, 1e-7
                    run = self.generalized("planck_spectrum_sweep", temperature_k=temperature,
                                           wavelength_min_m=start, duration_s=span,
                                           steps=steps, sample_count=steps + 1)
                    rows = run["samples"]
                    self.assertEqual(len(rows), steps + 1)
                    wavelengths = [r["wavelength_m"] for r in rows]
                    observed = [r["spectral_exitance_w_m3"] for r in rows]
                    expected = [math.pi * planck_blackbody_radiation(
                        temperature_k=temperature, wavelength_m=w)["spectral_radiance_w_m3_sr"]
                                for w in wavelengths]
                    peak = max(observed)
                    self.assertGreater(peak, 0)
                    for i, w in enumerate(wavelengths):
                        self.assertAlmostEqual((w - start) / span, i / steps, places=12)
                    peak_i = observed.index(peak)
                    self.assertGreater(peak_i, 0)
                    self.assertLess(peak_i, steps)
                    self.assertLessEqual(wavelengths[peak_i - 1], ref["wien_peak_wavelength_m"])
                    self.assertGreaterEqual(wavelengths[peak_i + 1], ref["wien_peak_wavelength_m"])
                    check({"series_error": series_error([v / peak for v in expected],
                                                         [v / peak for v in observed]),
                           "fraction": run["relative_band_fraction"],
                           "sb_error": abs(run["stefan_boltzmann_w_m2"] / ref["total_exitance_w_m2"] - 1)},
                          {"spectrum": ("series_error", "<=", 1e-12),
                           "positive": ("fraction", ">", 0),
                           "finite_band": ("fraction", "<", 1),
                           "bolometric": ("sb_error", "<=", 1e-12)})
                    independent_integral = math.fsum((a + b) / 2 * (w1 - w0)
                        for a, b, w0, w1 in zip(observed, observed[1:], wavelengths, wavelengths[1:]))
                    self.assertAlmostEqual(run["integrated_exitance_w_m2"] / independent_integral, 1.0, places=12)
                    errors.append(run["integrated_exitance_w_m2"])
            self.assertLess(abs(errors[1] - errors[2]), abs(errors[0] - errors[2]))

    def test_grating_nongrazing_orders_and_neighboring_minima(self):
        pitch, wavelength = 2e-6, 5e-7
        for order in (1, 2, 3):
            for slits in (8, 16):
                with self.subTest(order=order, slits=slits):
                    ref = diffraction_grating_orders(grating_pitch_m=pitch, wavelength_m=wavelength,
                                                     num_slits=slits, order_m=order)
                    self.assertEqual(ref["max_observable_order"], 3.0)
                    self.assertEqual(ref["resolving_power"], order * slits)
                    peak = ref["diffraction_angle_rad"]
                    lower, upper = (math.asin((order + sign / slits) * wavelength / pitch)
                                    for sign in (-1, 1))
                    for angle, expected in ((lower, 0.), (peak, 1.), (upper, 0.)):
                        run = self.generalized("diffraction_grating_sweep", duration_s=angle,
                                               grating_pitch_m=pitch, wavelength_m=wavelength,
                                               num_slits=slits, steps=128, sample_count=129)
                        self.assertEqual(len(run["samples"]), 129)
                        self.assertAlmostEqual(run["samples"][-1]["angle_rad"], angle, places=12)
                        self.assertAlmostEqual(run["samples"][-1]["intensity"], expected, places=12)
                    # The finite-slit central lobe shrinks with N in sin(theta).
                    self.assertAlmostEqual((math.sin(upper) - math.sin(lower)) * pitch / wavelength,
                                           2 / slits, places=12)
        with self.assertRaises(ValueError):
            diffraction_grating_orders(grating_pitch_m=pitch, wavelength_m=wavelength, order_m=4)

    def test_acoustic_modes_effective_length_and_end_conditions(self):
        for closed in (False, True):
            for harmonic in (1, 2, 3):
                for radius in (0., 0.02):
                    with self.subTest(closed=closed, harmonic=harmonic, radius=radius):
                        ref = acoustic_pipe_resonance(closed_one_end=closed, harmonic_k=harmonic,
                                                      pipe_radius_m=radius)
                        length, wavelength = ref["effective_length_m"], ref["wavelength_m"]
                        # FFSS sweeps its supplied length; supply the SSIS
                        # effective length explicitly, not the physical tube.
                        run = self.generalized("acoustic_pipe_mode_sweep", duration_s=length,
                                               closed_one_end=closed, harmonic_k=harmonic,
                                               steps=240, sample_count=241)
                        rows = run["samples"]
                        self.assertEqual(len(rows), 241)
                        self.assertAlmostEqual(rows[-1]["position_m"], length, places=12)
                        observed = [r["displacement_envelope"] for r in rows]
                        expected = [abs(math.sin(2 * math.pi * r["position_m"] / wavelength))
                                    for r in rows]
                        check({"error": series_error(expected, observed),
                               "frequency": abs(ref["frequency_hz"] * wavelength / 340. - 1)},
                              {"envelope": ("error", "<=", 1e-12),
                               "frequency": ("frequency", "<=", 1e-12)})
                        self.assertAlmostEqual(observed[0], 0., places=12)
                        self.assertAlmostEqual(observed[-1], 1. if closed else 0., places=12)

    def test_rlc_steady_state_half_power_and_bandwidth(self):
        ref = ac_rlc_resonance()
        center = ref["resonance_omega_rad_s"]
        self.assertAlmostEqual(ref["half_power_upper_rad_s"] - ref["half_power_lower_rad_s"],
                               ref["half_power_bandwidth_rad_s"], places=10)
        observed = []
        for omega in (ref["half_power_lower_rad_s"], center, ref["half_power_upper_rad_s"]):
            target = ac_rlc_resonance(drive_omega_rad_s=omega, v_rms_v=100 / math.sqrt(2))
            for points_per_cycle in (64, 128):
                with self.subTest(omega=omega, points_per_cycle=points_per_cycle):
                    cycles = 32
                    steps = cycles * points_per_cycle
                    run = self.generalized("ac_rlc_resonance", drive_omega_rad_s=omega,
                                           duration_s=cycles * 2 * math.pi / omega,
                                           steps=steps, sample_count=steps + 1, v_peak_v=100.)
                    rows = run["samples"]
                    self.assertEqual(len(rows), steps + 1)
                    # One complete late cycle, omit the duplicated endpoint.
                    rms = math.sqrt(math.fsum(r["current_a"]**2 for r in rows[-points_per_cycle-1:-1])
                                    / points_per_cycle)
                    self.assertLess(abs(rms / target["current_rms_a"] - 1), 2e-4)
            observed.append(rms)
        for edge in (observed[0], observed[2]):
            self.assertAlmostEqual((edge / observed[1])**2, 0.5, delta=2e-4)

    def test_rayleigh_to_shockley_every_observation(self):
        # Check the grid independently before comparing every measured column.
        cases = (
            ("rayleigh_wavelength_sweep", "rayleigh_scattering_extinction",
             "wavelength_m", 4e-7, 7e-7, ("optical_depth", "transmittance")),
            ("physical_pendulum_pivot_sweep", "physical_pendulum_steiner",
             "pivot_distance_m", .05, .8, ("period_s", "moment_of_inertia_kg_m2")),
            ("langmuir_hinshelwood_pressure_sweep", "langmuir_hinshelwood_catalysis",
             "pressure_a_pa", 0, 12, ("reaction_rate", "coverage_a")),
            ("starling_capillary_length_sweep", "starling_capillary_filtration",
             "axial_fraction", 0, 1, ("net_filtration_pressure_mmhg", "filtration_flux")),
            ("dupuit_aquifer_profile_sweep", "dupuit_unconfined_aquifer",
             "x_m", 0, 100, ("water_table_head_m",)),
            ("shockley_diode_voltage_sweep", "shockley_diode_iv",
             "bias_voltage_v", -2, .5, ("diode_current_a", "dynamic_conductance_s")),
        )
        for sweep, model, axis, start, end, fields in cases:
            with self.subTest(model=model):
                options = {"v_min_v": start} if axis == "bias_voltage_v" else {}
                rows = self.generalized(sweep, duration_s=end, steps=100,
                                        sample_count=101, **options)["samples"]
                self.assertEqual(len(rows), 101)
                for i, row in enumerate(rows):
                    x = start + (end - start) * i / 100
                    self.assertEqual(set(row), {axis, *fields})
                    self.assertTrue(math.isclose(row[axis], x, rel_tol=1e-13), (i, row))
                    expected = solve_exam_reference(model, **{axis: x})
                    if axis == "bias_voltage_v":
                        expected["dynamic_conductance_s"] = 1 / expected["dynamic_resistance_ohm"]
                    for field in fields:
                        self.assertTrue(math.isfinite(row[field]) and math.isclose(
                            row[field], expected[field], rel_tol=1e-12),
                            (i, field, row[field], expected[field]))

    def test_domain_and_sampling_boundaries(self):
        # Each of the 19 models has at least one common invalid physical input.
        invalid = {
            "two_body_spring": {"m1_kg": 0.},
            "conductor_rail": {"capacitance_f": 0.},
            "adiabatic_piston": {"gamma": 1.},
            "michaelis_menten": {"s0": -1.},
            "cart_pendulum": {"length_m": 0.},
            "rlc_circuit": {"capacitance_f": 0.},
            "viscous_projectile": {"mass_kg": 0.},
            "consecutive_reaction": {"k1": -1.},
            "logistic_growth": {"carrying_capacity": 0.},
            "damped_driven_oscillator": {"mass_kg": 0.},
            "charged_particle_em": {"mass_kg": 0.},
            "kepler_orbit": {"r0_m": 0.},
            "predator_prey": {"beta": -1.},
            "two_body_thermal": {"t1_0_k": 0.},
            "coupled_modes": {"wall_k": 0.},
            "mutual_inductance": {"mutual_m_h": 1.},
            "atmospheric_profile": {"t0_k": 0.},
            "reversible_reaction": {"kf": -1.},
            "sir_epidemic": {"population": 0.},
        }
        self.assertEqual(set(invalid), set(CONSERVATION))
        for model, name, entry, _, _ in EXACT:
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    self.reference(model, name)(0., **invalid[model])
                with self.assertRaises(ValueError):
                    self.simulator(model, entry)(**invalid[model])
        limited_refs = {
            "adiabatic_piston": "adiabatic_piston_small_oscillation",
            "cart_pendulum": "cart_pendulum_small_oscillation",
            "damped_driven_oscillator": "damped_driven_oscillator_steady",
            "kepler_orbit": "kepler_orbit_elements",
            "predator_prey": "predator_prey_invariant",
            "sir_epidemic": "sir_epidemic_thresholds",
        }
        self.assertEqual(set(limited_refs), set(LIMITED))
        for model, name in limited_refs.items():
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    self.reference(model, name)(**invalid[model])
                with self.assertRaises(ValueError):
                    self.simulator(model)(**invalid[model])
        # Valid transient numerical motion is not an admissible bound-orbit
        # or steady-state analytic reference in these regimes.
        with self.assertRaises(ValueError):
            self.reference("kepler_orbit", "kepler_orbit_elements")(v_perp0_mps=2.)
        unbound = self.simulator("kepler_orbit")(duration_s=.1, v_perp0_mps=2.)
        self.assertGreater(unbound["specific_energy_j_per_kg"], 0.)
        with self.assertRaises(ValueError):
            self.reference("damped_driven_oscillator", "damped_driven_oscillator_steady")(damping_newtons_times_seconds_per_meter=0.)
        transient = self.simulator("damped_driven_oscillator")(duration_s=.1, damping_newtons_times_seconds_per_meter=0.)
        self.assertTrue(math.isfinite(transient["x_m"]))
        # The current analytic rail API is restricted to nonnegative speed,
        # whereas FFSS also allows a signed velocity. Do not compare outside
        # the intersection or silently coerce a negative velocity to zero.
        with self.assertRaises(ValueError):
            self.reference("conductor_rail", "conductor_rail_capacitor")(0., v0_mps=-1.)
        signed = self.simulator("conductor_rail", "simulate_conductor_rail_capacitor")(
            duration_s=0., v0_mps=-1.)
        self.assertAlmostEqual(signed["current_a"], -.1, places=14)
        sim = self.simulator("conductor_rail", "simulate_conductor_rail_capacitor")
        self.assertEqual(sim(steps=4, sample_count=0)["samples"], [])
        self.assertEqual(len(sim(steps=4, sample_count=1)["samples"]), 1)
        self.assertEqual(len(sim(steps=4, sample_count=99)["samples"]), 5)
        self.assertEqual(sim(duration_s=0., steps=4, sample_count=1)["samples"][0]["current_a"], .5)


class EvidenceTests(unittest.TestCase):
    def test_exam_checkout_rejects_wrong_revision_missing_and_modified_source(self):
        # Independent local commit so CI's shared sparse checkout is never
        # mutated by negative tests (including concurrent pytest/unittest).
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exam_git(root, "init", "-q")
            package = root / "fluidlib"
            package.mkdir()
            for name in ("__init__", "simulation_inputs", "rk4", "observation_axis",
                         "generalized_exam_suite", "generalized_exam_engine",
                         "generalized_exam_wave_fixture", "fixture_sim"):
                (package / f"{name}.py").write_bytes(b"# fixture\n")
            exam_git(root, "add", "fluidlib")
            exam_git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                     "commit", "-qm", "exam fixture")
            sha = exam_git(root, "rev-parse", "HEAD").strip()
            self.assertEqual(verify_exam_checkout(root, sha),
                             (sha, ["generalized_exam_wave_fixture"]))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                verify_exam_checkout(root, "0" * 40)
            for name in ("generalized_exam_wave_fixture.py", "generalized_exam_engine.py",
                         "simulation_inputs.py", "observation_axis.py", "fixture_sim.py"):
                with self.subTest(name=name):
                    source = package / name
                    original = source.read_bytes()
                    source.unlink()
                    with self.assertRaisesRegex(ValueError, "sparse checkout source"):
                        verify_exam_checkout(root, sha)
                    source.write_bytes(b"# modified\n")
                    with self.assertRaisesRegex(ValueError, "differs from pinned blob"):
                        verify_exam_checkout(root, sha)
                    source.write_bytes(original)
            extra = package / "generalized_exam_wave_untracked.py"
            extra.write_bytes(b"# unexpected\n")
            with self.assertRaisesRegex(ValueError, "unexpected exam wave"):
                verify_exam_checkout(root, sha)
            extra.unlink()
            self.assertEqual(verify_exam_checkout(root, sha)[0], sha)

    def test_missing_and_old_current_fail_even_if_energy_passes(self):
        # The waveform contract must reject incomplete or invalid series.
        for reference, observed in (
            ([], []),
            ([.5, .25], [.25]),
            ([.5, .25], [None, .25]),
            ([None, .25], [.5, .25]),
            ([True], [1.]),
            ([1.], [False]),
            ([float("nan")], [1.]),
            ([1.], [float("inf")]),
            ([-1e308], [1e308]),
        ):
            with self.subTest(reference=reference, observed=observed):
                with self.assertRaises(ValueError):
                    series_error(reference, observed)
        self.assertGreater(series_error([.5, .25], [.5 / 11., .25 / 11.]), .4)
        self.assertEqual(series_error([1., -2.], [.75, -1.5]), .5)
        self.assertEqual(series_error([0., 0.], [0., 0.]), 0.)


if __name__ == "__main__":
    unittest.main()
