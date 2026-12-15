"""SSIS #245 / FFSS #152: matched observations, not interchangeable models.

Time labels in some generalized FFSS models are legacy coordinates: hours
(Luria), minutes (Bergman, renal), days (SEIR), cm (Beer-Lambert). Compare at
the model's physical coordinate, not a fictitious conversion to seconds.
Sweep agreement checks a shared formula; only integrated trajectories test
the numerical method. Equilibrium/linearized/statistical models do not
supply an exact oracle for the full transient.
"""
import importlib, json, math, pkgutil, unittest
from pathlib import Path
from unittest.mock import patch

import test_exam_science_cross_repo as cross
import ssislib
from ssislib import exam_science_catalog as catalog
from ssislib.exam_science_wave_helmholtz_lithosphere import MODELS

PAIRS = {
    "helmholtz_coil_field": "helmholtz_axial_field_profile",
    "foucault_coriolis_precession": "coriolis_deflection_sim",
    "autocatalytic_reaction_kinetics": "autocatalytic_reaction_sim",
    "luria_delbruck_poisson": "luria_delbruck_growth_sim",
    "windkessel_arterial_pressure": "windkessel_cardiac_cycle_sim",
    "water_wave_dispersion": "water_wave_packet_sweep",
    "viscoelastic_maxwell_relaxation": "viscoelastic_maxwell_sim",
    "dielectric_capacitor_energy": "dielectric_capacitor_sweep",
    "beer_lambert_photochemistry": "beer_lambert_depth_profile",
    "bergman_glucose_insulin": "bergman_glucose_insulin_sim",
    "seir_epidemic_threshold": "seir_epidemic_sim",
    "eddington_luminosity_limit": "eddington_radiation_sweep",
    "gauss_charged_sphere": "gauss_sphere_radial_profile",
    "coupled_pendulum_beats": "coupled_pendulum_verlet",
    "marcus_electron_transfer": "marcus_driving_force_sweep",
    "two_state_protein_folding": "protein_folding_chevron_sweep",
    "renal_clearance_gfr": "renal_clearance_washout_sim",
    "mantle_rayleigh_convection": "mantle_rayleigh_sweep",
    "crossed_eb_cycloid_drift": "crossed_eb_cycloid_sim",
    "relativistic_doppler_optics": "relativistic_doppler_angle_sweep",
    "debye_huckel_activity": "debye_huckel_ionic_sweep",
    "boltzmann_ion_channel": "ion_channel_voltage_sweep",
    "davenport_acid_base": "davenport_co2_titration_sweep",
    "oceanic_lithosphere_cooling": "lithosphere_age_cooling_sweep",
}

# Reference ID, observed axis, start/end, reference coordinate, explicit fields.
# Signed driving force, wave number -> wavelength and other nonidentity units
# are handled explicitly below rather than by intersecting dictionary keys.
SWEEPS = (
    ("helmholtz_coil_field", "axial_z_m", -.1, .1, "axial_z_m", "magnetic_field_t"),
    ("water_wave_dispersion", "wavenumber_per_m", 1., 400., "wavelength_m",
     "phase_velocity_mps group_velocity_mps"),
    ("dielectric_capacitor_energy", "insertion_x_m", 0., .1, "insertion_x_m",
     "capacitance_f stored_energy_j"),
    ("marcus_electron_transfer", "driving_force_ev", 0., 1.6, "delta_g0_ev", "rate_constant_per_s"),
    ("two_state_protein_folding", "denaturant_m", 0., 8., "denaturant_m",
     "observed_rate_per_s folded_fraction"),
    ("mantle_rayleigh_convection", "delta_temp_k", 0., 3000., "delta_temp_k",
     "rayleigh_number nusselt_number"),
    ("relativistic_doppler_optics", "angle_deg", 0., 180., "angle_deg",
     "observed_freq_hz redshift_z"),
    ("debye_huckel_activity", "molality_mol_kg", 0., .05, "molality_mol_kg",
     "ionic_strength_mol_kg mean_activity_coeff"),
    ("boltzmann_ion_channel", "membrane_voltage_mv", -100., 60., "membrane_voltage_mv",
     "open_probability channel_current_pa"),
    ("oceanic_lithosphere_cooling", "age_myr", 1., 100., "age_myr",
     "heat_flow_w_m2 seafloor_depth_m"),
)

def solve(model, **options):
    return catalog.solve_exam_reference(model, **options)


class WaveRegistrationTests(unittest.TestCase):
    def test_ssis_registration_and_duplicate_rejection(self):
        cross.check({"ids": list(MODELS), "base": len(catalog.EXAM_REFERENCE_BASE_CATALOG),
                     "pairs": len(set(PAIRS.values()))},
                    {"coverage": ("ids", "set_equals", list(PAIRS)),
                     "base": ("base", "==", 80), "pairs": ("pairs", "==", 24)})
        # Compare every currently discovered wave, not just #245. Registration
        # order and object identity matter as much as set membership.
        names = sorted(info.name for info in pkgutil.iter_modules(ssislib.__path__)
                       if info.name.startswith("exam_science_wave_"))
        modules = [importlib.import_module(f"ssislib.{name}") for name in names]
        ids = list(catalog.EXAM_REFERENCE_BASE_CATALOG)
        for module in modules:
            for key, model in module.MODELS.items():
                self.assertIs(catalog.EXAM_REFERENCE_CATALOG[key], model)
            ids.extend(module.MODELS)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(list(catalog.EXAM_REFERENCE_CATALOG), ids)

        first = next(iter(MODELS))
        base = catalog.EXAM_REFERENCE_BASE_CATALOG
        with patch.object(catalog, "EXAM_REFERENCE_CATALOG", dict(base, **{first: object()})):
            with self.assertRaisesRegex(ValueError, "duplicate exam reference system_id"):
                catalog._register_wave_models()
        # The same ID in two wave modules must also fail.
        other = next(module for module in modules if module.MODELS is not MODELS)
        with patch.dict(other.MODELS, {first: MODELS[first]}):
            with patch.object(catalog, "EXAM_REFERENCE_CATALOG", dict(base)):
                with self.assertRaisesRegex(ValueError, "duplicate exam reference system_id"):
                    catalog._register_wave_models()


class WaveCrossRepo(cross.ExamProvider, unittest.TestCase):
    def test_invalid_inputs_rejected_by_both_dispatchers(self):
        invalid = {
            "helmholtz_coil_field": {"coil_radius_m": 0.},
            "foucault_coriolis_precession": {"latitude_deg": 91.},
            "autocatalytic_reaction_kinetics": {"b0_m": 0.},
            "luria_delbruck_poisson": {"mutation_rate_per_div": 1.},
            "windkessel_arterial_pressure": {"arterial_compliance_ml_mmhg": 0.},
            "water_wave_dispersion": {"depth_m": 0.},
            "viscoelastic_maxwell_relaxation": {"viscosity_pa_s": 0.},
            "dielectric_capacitor_energy": {"dielectric_kappa": .5},
            "beer_lambert_photochemistry": {"conc_mol_l": -1.},
            "bergman_glucose_insulin": {"p2_per_min": 0.},
            "seir_epidemic_threshold": {"gamma_per_day": 0.},
            "eddington_luminosity_limit": {"stellar_mass_kg": 0.},
            "gauss_charged_sphere": {"sphere_radius_m": 0.},
            "coupled_pendulum_beats": {"mass_kg": 0.},
            "marcus_electron_transfer": {"temperature_k": 0.},
            "two_state_protein_folding": {"kf0_per_s": 0.},
            "renal_clearance_gfr": {"gfr_ml_min": 0.},
            "mantle_rayleigh_convection": {"kinematic_viscosity_m2_s": 0.},
            "crossed_eb_cycloid_drift": {"mass_kg": 0.},
            "relativistic_doppler_optics": {"beta": 1.},
            "debye_huckel_activity": {"cation_charge": 0},
            "boltzmann_ion_channel": {"slope_factor_mv": 0.},
            "davenport_acid_base": {},  # distinct inputs below
            "oceanic_lithosphere_cooling": {"mantle_temp_k": 200.},
        }
        self.assertEqual(set(invalid), set(PAIRS))
        numerical = {}
        for model, options in invalid.items():
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    solve(model, **(options if options else {"pco2_mmhg": 0.}))
            numerical[PAIRS[model]] = (
                {"clearance_ml_min": -1.} if model == "renal_clearance_gfr" else
                {"pco2_min_mmhg": 0.} if model == "davenport_acid_base" else options)
        evidence = self.provider_json("""
import json, sys
from fluidlib.generalized_exam_suite import simulate_exam_system
rejected = []
for key, options in json.loads(sys.argv[1]).items():
    try:
        simulate_exam_system(key, **options)
    except ValueError:
        rejected.append(key)
print(json.dumps(rejected))
""", json.dumps(numerical))
        cross.check({"ids": evidence}, {"invalid": ("ids", "set_equals", list(numerical))})

    def test_dispatch_rejects_unknown_id_and_invalid_sampling(self):
        with self.assertRaises(ValueError):
            solve("not_an_exam_reference")
        evidence = self.provider_json("""
import json, sys
from fluidlib.generalized_exam_suite import simulate_exam_system
rejected = []
for key in json.loads(sys.argv[1]):
    try:
        simulate_exam_system(key, steps=0, sample_count=17)
    except ValueError:
        rejected.append(key)
try:
    simulate_exam_system("not_an_exam_simulation")
except ValueError:
    rejected.append("unknown")
print(json.dumps(rejected))
""", json.dumps(list(PAIRS.values())))
        cross.check({"ids": evidence},
                    {"rejected": ("ids", "set_equals", [*PAIRS.values(), "unknown"])})

    def test_ffss_discovery_and_duplicate_rejection(self):
        # pkgutil can only see the files actually acquired. Compare against
        # the full pinned tree so even a later (unpaired) wave cannot silently
        # disappear from a sparse checkout.
        tree = cross._cli.run_command(
            cross._cli.Command(["git", "-C", str(self.root), "ls-tree", "-r",
                                "--name-only", self.sha, "fluidlib"]),
            check=True, timeout=10, max_output_bytes=100_000)
        paths = set(tree.stdout.splitlines())
        required = {p for p in paths
                    if p.startswith("fluidlib/generalized_exam_") and p.endswith(".py")}
        self.assertIn("fluidlib/generalized_exam_engine.py", required)
        self.assertIn("fluidlib/generalized_exam_suite.py", required)
        names = sorted(Path(p).stem for p in required
                       if p.startswith("fluidlib/generalized_exam_wave_"))
        self.assertGreaterEqual(len(names), 4)
        for path in sorted(required):
            self.assertTrue((self.root / path).is_file(), f"missing from sparse checkout: {path}")

        # Run in the actual staged root, not the SSIS interpreter's sys.path.
        evidence = self.provider_json("""
import json, pkgutil
from unittest.mock import patch
import fluidlib
from fluidlib import generalized_exam_suite as suite
from fluidlib import generalized_exam_engine as engine
import importlib
names = sorted(info.name for info in pkgutil.iter_modules(fluidlib.__path__)
               if info.name.startswith('generalized_exam_wave_'))
modules = [importlib.import_module('fluidlib.' + name) for name in names]
ids = [key for module in modules for key in module.EXAM_SIMS]
def rejects(base):
    try:
        suite._discover_exam_waves(base)
    except ValueError as exc:
        return 'duplicate exam system_id' in str(exc)
    return False
first = next(iter(modules[0].EXAM_SIMS))
base_duplicate = rejects(dict(suite.BASE_EXAM_SIM_CATALOG, **{first: object()}))
# Inject the first wave's ID into a second wave; restore afterwards.
with patch.dict(modules[1].EXAM_SIMS, {first: modules[0].EXAM_SIMS[first]}):
    wave_duplicate = rejects(suite.BASE_EXAM_SIM_CATALOG)
print(json.dumps({
    'base': len(suite.BASE_EXAM_SIM_CATALOG), 'waves': ids, 'names': names,
    'catalog': list(suite.EXAM_SIM_CATALOG),
    'disjoint': not (set(suite.BASE_EXAM_SIM_CATALOG) & set(ids)),
    'ordered': list(suite.EXAM_SIM_CATALOG) == list(suite.BASE_EXAM_SIM_CATALOG) + ids,
    'identity': all(suite.EXAM_SIM_CATALOG[key] is fn for module in modules
                    for key, fn in module.EXAM_SIMS.items()),
    'engine': suite.run_generalized_rk4 is engine.run_generalized_rk4
              and suite.run_generalized_verlet is engine.run_generalized_verlet,
    'unique': len(ids) == len(set(ids)), 'base_duplicate': base_duplicate,
    'wave_duplicate': wave_duplicate,
}))
""")
        self.assertEqual(evidence["names"], names)
        self.assertEqual(len(evidence["catalog"]), len(set(evidence["catalog"])))
        self.assertEqual(len(evidence["catalog"]), evidence["base"] + len(evidence["waves"]))
        cross.check(evidence, {
            "base": ("base", "==", 81), "waves": ("waves", "covers_nonempty", list(PAIRS.values())),
            "catalog": ("catalog", "covers_nonempty", list(PAIRS.values())),
            **{k: (k, "==", True) for k in
               ("ordered", "identity", "engine", "unique", "disjoint", "base_duplicate", "wave_duplicate")},
        })

    def observations(self, model, start, end, *, axis="time_s", duration=None, steps=512, **options):
        result = self.generalized(PAIRS[model], duration_s=end if duration is None else duration,
                                  steps=steps, sample_count=cross.SAMPLES, **options)
        rows = result["samples"]
        self.assertEqual(len(rows), cross.SAMPLES)
        self.assertTrue(all(math.isfinite(x) for row in rows for x in row.values()))
        self.assert_series([start + (end - start) * i / (cross.SAMPLES - 1) for i in range(cross.SAMPLES)],
                           [r[axis] for r in rows], 2e-12)
        return result, rows

    def assert_series(self, expected, observed, tolerance, *, scale=None):
        # Normalize *before* metrics to keep the native unit scale (including
        # joules for individual particles and tiny capacitor values).
        scale = scale if scale is not None else max(map(abs, expected)) or 1.
        error = cross.series_error([x / scale for x in expected], [x / scale for x in observed])
        cross.check({"error": error}, {"tolerance": ("error", "<=", tolerance)})
        return error

    def compare_rows(self, expected, observed, fields, tolerance):
        return max(self.assert_series([r[key] for r in expected], [r[key] for r in observed], tolerance)
                   for key in fields.split())

    def balance(self, result, values, scale, tolerance=1e-9, key="max_invariant_error"):
        self.assert_series([values[0]] * len(values), values, tolerance, scale=scale)
        cross.check({"reported": result[key] / scale},
                    {"nonnegative": ("reported", ">=", 0.), "balance": ("reported", "<=", tolerance)})

    def test_pointwise_sweeps(self):
        for model, axis, start, end, coordinate, fields in SWEEPS:
            with self.subTest(model=model):
                duration = end - start if model == "boltzmann_ion_channel" else end
                result, rows = self.observations(model, start, end, axis=axis, duration=duration)
                def param(row):
                    value = row[axis]
                    if model == "water_wave_dispersion":
                        value = 2 * math.pi / value
                    elif model == "marcus_electron_transfer":
                        value = -value
                    return value
                expected = [solve(model, **{coordinate: param(row)}) for row in rows]
                self.compare_rows(expected, rows, fields, 2e-12)
                if model == "dielectric_capacitor_energy":
                    self.assert_series([expected[-1]["pull_force_n"]], [result["pull_force_n"]], 1e-12)
                    # At fixed voltage, source work pays for field energy
                    # and mechanical work; stored energy alone grows.
                    residual = [(r["capacitance_f"] - rows[0]["capacitance_f"]) * 100**2
                                - (r["stored_energy_j"] - rows[0]["stored_energy_j"])
                                - result["pull_force_n"] * r[axis] for r in rows]
                    self.balance(result, residual, rows[-1]["stored_energy_j"],
                                 key="max_conservation_error")
                elif model == "marcus_electron_transfer":
                    self.assertEqual(max(rows, key=lambda r: r["rate_constant_per_s"])[axis], .8)
                elif model == "boltzmann_ion_channel":
                    self.assertEqual(rows[-1]["channel_current_pa"], 0.)

    def test_eddington_and_davenport_equilibrium(self):
        model = "eddington_luminosity_limit"
        limit = solve(model)["eddington_luminosity_w"]
        result, rows = self.observations(model, .1, 1.5, axis="eddington_ratio")
        expected = [-solve(model, luminosity_w=limit * r["eddington_ratio"])["effective_gravity_factor"]
                    * result["surface_gravity_mps2"] for r in rows]
        self.assert_series(expected, [r["net_outward_accel_mps2"] for r in rows], 1e-12)
        model = "davenport_acid_base"
        _, rows = self.observations(model, 20., 80., axis="pco2_mmhg", duration=60.)
        # FFSS solves a buffer-line intersection numerically; SSIS evaluates
        # the acid-base equilibrium at that observed bicarbonate and CO2.
        self.assert_series([solve(model, pco2_mmhg=r["pco2_mmhg"], hco3_meq_l=r["hco3_meq_l"])["ph"]
                            for r in rows], [r["ph"] for r in rows], 1e-12)
        self.assert_series([24. - 21.5 * (r["ph"] - 7.4) for r in rows],
                           [r["hco3_meq_l"] for r in rows], 1e-12)

    def test_rk4_closed_form_and_balances(self):
        for model, end, fields, options in (
            ("autocatalytic_reaction_kinetics", 10., "conc_a_m conc_b_m", {}),
            ("viscoelastic_maxwell_relaxation", 2., "stress_pa dissipated_energy_j_m3", {}),
            ("beer_lambert_photochemistry", 1., "transmitted_flux_w_m2 absorbed_flux_w_m2", {}),
            ("windkessel_arterial_pressure", 2., "pressure_mmhg", {"peak_inflow_ml_s": 0.}),
        ):
            with self.subTest(model=model):
                errors = []
                for steps in (64, 128, 256, 512):
                    result, rows = self.observations(model, 0., end, steps=steps, **options)
                    if model == "beer_lambert_photochemistry":
                        expected = [solve(model, path_length_cm=r["time_s"]) for r in rows]
                        for r in expected:
                            r["transmitted_flux_w_m2"] = 100. * r["transmittance"]
                        values = [r["transmitted_flux_w_m2"] + r["absorbed_flux_w_m2"] for r in rows]
                    elif model == "windkessel_arterial_pressure":
                        expected = [{"pressure_mmhg": solve(model, time_s=r["time_s"],
                                    systolic_pressure_mmhg=80.)["diastolic_pressure_mmhg"]} for r in rows]
                        values = [1.5 * r["pressure_mmhg"] - r["inflow_volume_ml"] + r["outflow_volume_ml"]
                                  for r in rows]
                    else:
                        expected = [solve(model, time_s=r["time_s"]) for r in rows]
                        values = ([r["conc_a_m"] + r["conc_b_m"] for r in rows]
                                  if model == "autocatalytic_reaction_kinetics" else
                                  [r["stress_pa"]**2 / 2e6 + r["dissipated_energy_j_m3"] for r in rows])
                    errors.append(self.compare_rows(expected, rows, fields, 1e-5))
                    self.balance(result, values, values[0], tolerance=1e-6)
                cross.check({"fine": errors[-1]}, {"fine": ("fine", "<=", 2e-9)})
                for coarse, fine in zip(errors, errors[1:]):
                    self.assertLessEqual(fine, coarse / 6 + 1e-12)
        # The driven cardiac cycle is NOT the unforced analytic decay.
        result, rows = self.observations("windkessel_arterial_pressure", 0., .8)
        self.balance(result, [1.5 * r["pressure_mmhg"] - r["inflow_volume_ml"] + r["outflow_volume_ml"]
                              for r in rows], 120.)
        self.assertGreater(result["inflow_volume_ml"], 0.)

    def test_gauss_radial_integration(self):
        model = "gauss_charged_sphere"
        for charge in (1e-6, -1e-6):
            errors = []
            for steps in (64, 128, 256, 512):
                result, rows = self.observations(model, 0., .2, axis="radial_r_m",
                                                steps=steps, total_charge_c=charge)
                expected = [solve(model, radial_r_m=r["radial_r_m"], total_charge_c=charge) for r in rows]
                self.compare_rows(expected, rows, "electric_field_v_m", 1e-12)
                errors.append(self.compare_rows(expected, rows, "potential_v", 1e-6))
                cross.check(result, {"profile": ("max_relative_profile_error", "<=", 1e-6)})
            self.assertLess(errors[-1], errors[0] / 100)

    def test_coriolis_first_order_not_exact(self):
        model = "foucault_coriolis_precession"
        for latitude in (0., 35.6762, -35.6762):
            reference = solve(model, latitude_deg=latitude)
            result, rows = self.observations(model, 0., reference["fall_time_s"], latitude_deg=latitude)
            expected = [solve(model, latitude_deg=latitude, drop_height_m=9.80665 * r["time_s"]**2 / 2)
                        ["east_deflection_m"] for r in rows]
            error = self.assert_series(expected, [r["east_x_m"] for r in rows], 1e-6)
            self.assertGreater(error, 1e-10)  # finite-rotation model is not identical
            self.balance(result, [.5 * sum(r[k]**2 for k in ("vx_mps", "vy_mps", "vz_mps"))
                                  + 9.80665 * r["altitude_z_m"] for r in rows], 980.665)

    def test_luria_expected_events_not_mutant_count(self):
        model = "luria_delbruck_poisson"
        mu = 1e-5
        result, rows = self.observations(model, 0., 4., mutation_rate_per_div=mu)
        # Deterministic mean growth in hours; Poisson P0 is not measured by
        # a single deterministic growth trajectory.
        self.assert_series([1000. * math.exp(r["time_s"]) for r in rows],
                           [r["wildtype_cells"] + r["mutant_cells"] for r in rows], 1e-9)
        self.balance(result, [(r["wildtype_cells"] + r["mutant_cells"]) * math.exp(-r["time_s"])
                              for r in rows], 1000.)
        reference = solve(model, n_final_cells=1000. * math.exp(4.), mutation_rate_per_div=mu)
        # Independently integrate the numerical wildtype mutation flux on
        # the observed grid. At small mu, total vs wildtype division counts
        # differ by O(mu); trapezoid quadrature adds O(h^2) error.
        events = math.fsum(mu * (a["wildtype_cells"] + b["wildtype_cells"]) / 2
                           * (b["time_s"] - a["time_s"]) for a, b in zip(rows, rows[1:]))
        self.assert_series([reference["expected_mutation_events"]], [events], .006)
        self.assertGreater(result["mutant_cells"], reference["expected_mutation_events"])
        self.assertAlmostEqual(reference["zero_mutant_fraction_p0"] + reference["mutant_culture_fraction"], 1.)

    def test_bergman_steady_state_not_transient(self):
        model = "bergman_glucose_insulin"
        reference = solve(model)
        result, rows = self.observations(model, 0., 1000., steps=2048)
        self.assert_series([reference["steady_glucose_mg_dl"]], [result["glucose_mg_dl"]], 1e-8)
        self.assert_series([reference["remote_insulin_action_per_min"]],
                           [result["remote_insulin_per_min"]], 1e-8)
        self.assertNotAlmostEqual(rows[0]["glucose_mg_dl"], reference["steady_glucose_mg_dl"])
        self.balance(result, [r["glucose_mg_dl"] + r["cleared_glucose_mg_dl"] - .02 * 90. * r["time_s"]
                              for r in rows], 220.)

    def test_seir_linearized_growth_and_population(self):
        model = "seir_epidemic_threshold"
        for beta in (.05, .5):
            reference = solve(model, beta_per_day=beta)
            result, rows = self.observations(model, 0., 40., population=1e7, beta_per_day=beta)
            # The diseased eigenmode dominates after the initial transient;
            # use the interval before susceptible depletion, not the whole epidemic.
            a, b = rows[8], rows[12]
            growth = math.log((b["exposed"] + b["infected"]) / (a["exposed"] + a["infected"])) / 10.
            self.assertAlmostEqual(growth, reference["initial_growth_rate_per_day"], delta=5e-4)
            self.assertEqual(growth > 0., reference["r0"] > 1.)
            self.balance(result, [sum(r[k] for k in ("susceptible", "exposed", "infected", "recovered"))
                                  for r in rows], 1e7)

    def test_coupled_pendulum_linear_modes_and_verlet_energy(self):
        model = "coupled_pendulum_beats"
        reference = solve(model)
        errors = []
        for steps in (512, 1024, 2048, 4096):
            result, rows = self.observations(model, 0., 10., steps=steps)
            w1, w2 = reference["omega_in_phase_rad_s"], reference["omega_anti_phase_rad_s"]
            # Exactly the linearized system FFSS integrates, not a nonlinear pendulum.
            expected = [{"theta1_rad": .05 * (math.cos(w1*r["time_s"]) + math.cos(w2*r["time_s"])),
                         "theta2_rad": .05 * (math.cos(w1*r["time_s"]) - math.cos(w2*r["time_s"]))}
                        for r in rows]
            errors.append(self.compare_rows(expected, rows, "theta1_rad theta2_rad", .02))
            energy = [.25 * (r["omega1_rad_s"]**2 + r["omega2_rad_s"]**2)
                      + .25 * 9.80665 * (r["theta1_rad"]**2 + r["theta2_rad"]**2)
                      + .5 * (r["theta1_rad"] - r["theta2_rad"])**2 for r in rows]
            self.balance(result, energy, energy[0], tolerance=.01, key="max_energy_error")
        self.assertLess(errors[-1], 2e-4)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertLess(fine, coarse / 2.5)

    def test_renal_clearance_to_washout_balance(self):
        model = "renal_clearance_gfr"
        clearance = solve(model)["clearance_ml_min"]
        result, rows = self.observations(model, 0., 120., clearance_ml_min=clearance)
        # Washout integrates over minutes, not seconds; clearance is not
        # concentration. A one-compartment exponential is the separate oracle.
        self.assert_series([.1 * math.exp(-clearance / 14000. * r["time_s"]) for r in rows],
                           [r["plasma_conc_mg_ml"] for r in rows], 1e-10)
        self.balance(result, [14000. * r["plasma_conc_mg_ml"] + r["urine_solute_mg"] for r in rows], 1400.)

    def test_crossed_eb_cycloid_and_work(self):
        model = "crossed_eb_cycloid_drift"
        end = 4 * math.pi / solve(model)["cyclotron_omega_rad_s"]
        errors = []
        for steps in (128, 256, 512, 1024):
            result, rows = self.observations(model, 0., end, steps=steps)
            expected = [solve(model, time_s=r["time_s"]) for r in rows]
            errors.append(self.compare_rows(expected, rows, "x_m y_m", 1e-5))
            kinetic = [.5 * 9.1093837015e-31 * (r["vx_mps"]**2 + r["vy_mps"]**2) for r in rows]
            self.assert_series([r["kinetic_energy_j"] for r in expected], kinetic, 1e-5)
            scale = max(kinetic)
            self.balance(result, [k - 1.602176634e-19 * 1000. * r["y_m"] for k, r in zip(kinetic, rows)],
                         scale, tolerance=1e-5)
        self.assertLess(errors[-1], 1e-8)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertLess(fine, coarse / 6)


if __name__ == "__main__":
    unittest.main()
