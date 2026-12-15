"""Cross-provider contracts for SSIS #245 / FFSS #152, not a new solver.

Pointwise sweeps, exact ODE trajectories, limited approximations/steady states,
and conservation checks have distinct claims. Use native FFSS dispatch and SSIS
references, and the existing PythDRagoras/SakAnalytics evidence helpers.
"""
import math
import unittest
from pathlib import Path

from ssislib.exam_science_catalog import solve_exam_reference
from ssislib.exam_science_wave_helmholtz_lithosphere import MODELS
import test_exam_science_cross_repo as cross


# Explicit pairings: the providers deliberately have different system IDs.
PAIRS = {
    "helmholtz_axial_field_profile": "helmholtz_coil_field",
    "coriolis_deflection_sim": "foucault_coriolis_precession",
    "autocatalytic_reaction_sim": "autocatalytic_reaction_kinetics",
    "luria_delbruck_growth_sim": "luria_delbruck_poisson",
    "windkessel_cardiac_cycle_sim": "windkessel_arterial_pressure",
    "water_wave_packet_sweep": "water_wave_dispersion",
    "viscoelastic_maxwell_sim": "viscoelastic_maxwell_relaxation",
    "dielectric_capacitor_sweep": "dielectric_capacitor_energy",
    "beer_lambert_depth_profile": "beer_lambert_photochemistry",
    "bergman_glucose_insulin_sim": "bergman_glucose_insulin",
    "seir_epidemic_sim": "seir_epidemic_threshold",
    "eddington_radiation_sweep": "eddington_luminosity_limit",
    "gauss_sphere_radial_profile": "gauss_charged_sphere",
    "coupled_pendulum_verlet": "coupled_pendulum_beats",
    "marcus_driving_force_sweep": "marcus_electron_transfer",
    "protein_folding_chevron_sweep": "two_state_protein_folding",
    "renal_clearance_washout_sim": "renal_clearance_gfr",
    "mantle_rayleigh_sweep": "mantle_rayleigh_convection",
    "crossed_eb_cycloid_sim": "crossed_eb_cycloid_drift",
    "relativistic_doppler_angle_sweep": "relativistic_doppler_optics",
    "debye_huckel_ionic_sweep": "debye_huckel_activity",
    "ion_channel_voltage_sweep": "boltzmann_ion_channel",
    "davenport_co2_titration_sweep": "davenport_acid_base",
    "lithosphere_age_cooling_sweep": "oceanic_lithosphere_cooling",
}


def reference(sim_id, **params):
    return solve_exam_reference(PAIRS[sim_id], **params)


class HelmholtzLithosphereCrossRepo(cross.ExamProvider, unittest.TestCase):
    def test_pinned_tree_wave_discovery(self):
        # pkgutil alone cannot detect a missing sparse-checkout file: compare
        # the full immutable git tree to files actually imported by dispatch.
        tree = cross._cli.run_command(
            cross._cli.Command(["git", "-C", str(self.root), "ls-tree", "-r",
                                "--name-only", self.sha, "fluidlib"]),
            check=True, timeout=10, max_output_bytes=100_000)
        paths = set(tree.stdout.splitlines())
        expected = sorted(Path(p).stem for p in paths
                          if p.startswith("fluidlib/generalized_exam_wave_") and p.endswith(".py"))
        self.assertGreaterEqual(len(expected), 4)
        self.assertIn("fluidlib/generalized_exam_engine.py", paths)
        self.assertTrue((self.root / "fluidlib/generalized_exam_engine.py").is_file(),
                        "generalized_exam_engine.py missing from sparse checkout")
        for name in expected:
            self.assertTrue((self.root / "fluidlib" / f"{name}.py").is_file(), name)
        payload = self.provider_json(
            """
import importlib, json, pkgutil
import fluidlib
from fluidlib.generalized_exam_suite import BASE_EXAM_SIM_CATALOG, EXAM_SIM_CATALOG
from fluidlib.generalized_exam_suite import _discover_exam_waves
names = sorted(m.name for m in pkgutil.iter_modules(fluidlib.__path__)
               if m.name.startswith("generalized_exam_wave_"))
waves = {}
for name in names:
    module = importlib.import_module("fluidlib." + name)
    assert all(EXAM_SIM_CATALOG[k] is v for k, v in module.EXAM_SIMS.items())
    waves[name] = list(module.EXAM_SIMS)
key = next(iter(waves[names[0]]))
try:
    _discover_exam_waves({key: lambda: None})
except ValueError as error:
    assert "duplicate exam system_id" in str(error)
else:
    raise AssertionError("duplicate wave ID accepted")
print(json.dumps(dict(base=list(BASE_EXAM_SIM_CATALOG), catalog=list(EXAM_SIM_CATALOG),
                      waves=waves)))
""")
        self.assertEqual(list(payload["waves"]), expected)
        self.assertEqual(len(payload["base"]), 81)
        seen = payload["base"][:]
        for ids in payload["waves"].values():
            self.assertTrue(ids)
            seen.extend(ids)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(payload["catalog"], seen)
        self.assertEqual(set(PAIRS.values()), set(MODELS))
        self.assertEqual(len(PAIRS), 24)
        self.assertTrue(set(PAIRS) <= set(seen) - set(payload["base"]))

    def observe(self, sim_id, duration, axis, start=0.0, end=None, *, steps=256, **options):
        run = self.generalized(sim_id, duration_s=duration, steps=steps,
                               sample_count=cross.SAMPLES, **options)
        rows = run["samples"]
        self.assertEqual(len(rows), cross.SAMPLES)
        end = duration if end is None else end
        for i, row in enumerate(rows):
            expected = start + (end - start) * i / (cross.SAMPLES - 1)
            self.assertAlmostEqual(row[axis], expected, delta=1e-12 * max(abs(end-start), 1e-12))
            self.assertTrue(all(math.isfinite(v) for v in row.values()), row)
        return run, rows

    def matched(self, rows, expected, fields, tolerance=1e-11):
        # Scale by each expected quantity (so fF or nJ are not compared with
        # an arbitrary absolute 1-unit tolerance); reject missing fields.
        self.assertEqual(len(rows), len(expected))
        errors = []
        for field in fields.split():
            values = [r[field] for r in expected]
            scale = max(map(abs, values)) or 1.0
            actual = [r[field] for r in rows]
            with self.subTest(field=field):
                error = cross.series_error([v / scale for v in values],
                                           [v / scale for v in actual])
                cross.check({"error": error}, {"matched": ("error", "<=", tolerance)})
                errors.append(error)
        return max(errors)

    def invariant(self, values, initial, scale, tolerance=1e-10):
        error = cross.series_error([initial / scale] * len(values),
                                   [v / scale for v in values])
        cross.check({"error": error}, {"balance": ("error", "<=", tolerance)})

    def test_pointwise_sweeps_and_empirical_laws(self):
        # Exact agreement with a selected constitutive law is not proof of the
        # law outside its domain (e.g. Debye-Huckel, mantle, half-space cooling).
        # Each axis is explicit; duration_s is an overloaded FFSS sweep span.
        cases = (
            ("helmholtz_axial_field_profile", .1, "axial_z_m", -.1, .1,
             "magnetic_field_t", lambda x: {"axial_z_m": x}, {"current_a": 1.7}),
            ("water_wave_packet_sweep", 30., "wavenumber_per_m", 1., 30.,
             "phase_velocity_mps group_velocity_mps",
             lambda x: {"wavelength_m": 2 * math.pi / x}, {"depth_m": .5}),
            ("dielectric_capacitor_sweep", .1, "insertion_x_m", 0., .1,
             "capacitance_f stored_energy_j",
             lambda x: {"insertion_x_m": x}, {"dielectric_kappa": 2.5}),
            ("marcus_driving_force_sweep", 1.6, "driving_force_ev", 0., 1.6,
             "rate_constant_per_s", lambda x: {"delta_g0_ev": -x}, {}),
            ("protein_folding_chevron_sweep", 8., "denaturant_m", 0., 8.,
             "observed_rate_per_s folded_fraction", lambda x: {"denaturant_m": x}, {}),
            ("mantle_rayleigh_sweep", 3000., "delta_temp_k", 0., 3000.,
             "rayleigh_number nusselt_number", lambda x: {"delta_temp_k": x}, {}),
            ("relativistic_doppler_angle_sweep", 180., "angle_deg", 0., 180.,
             "observed_freq_hz redshift_z", lambda x: {"angle_deg": x}, {"beta": .4}),
            ("debye_huckel_ionic_sweep", .01, "molality_mol_kg", 0., .01,
             "ionic_strength_mol_kg mean_activity_coeff",
             lambda x: {"molality_mol_kg": x}, {}),
            ("ion_channel_voltage_sweep", 160., "membrane_voltage_mv", -100., 60.,
             "open_probability channel_current_pa", lambda x: {"membrane_voltage_mv": x}, {}),
            ("lithosphere_age_cooling_sweep", 100., "age_myr", 1., 100.,
             "heat_flow_w_m2 seafloor_depth_m", lambda x: {"age_myr": x}, {}),
        )
        for sim_id, duration, axis, start, end, fields, convert, options in cases:
            with self.subTest(system=sim_id):
                run, rows = self.observe(sim_id, duration, axis, start, end, **options)
                expected = [reference(sim_id, **convert(r[axis]), **options) for r in rows]
                self.matched(rows, expected, fields)
                if sim_id == "dielectric_capacitor_sweep":
                    self.assertAlmostEqual(run["pull_force_n"] / expected[-1]["pull_force_n"], 1.)
                    cross.check(run, {"balance": ("max_conservation_error", "<=", 1e-12)})
                if sim_id == "marcus_driving_force_sweep":
                    self.assertEqual(run["peak_rate_constant_per_s"], expected[len(rows)//2]["rate_constant_per_s"])

    def test_gauss_numeric_potential_including_surface(self):
        sim_id = "gauss_sphere_radial_profile"
        # Vacuum permittivity: E is continuous at the interior/exterior
        # boundary. Do not assert smooth RK4 order for a dielectric jump.
        for charge in (1e-6, -1e-6):
            with self.subTest(charge=charge):
                run, rows = self.observe(sim_id, .2, "radial_r_m", steps=1024,
                                         total_charge_c=charge)
                expected = [reference(sim_id, radial_r_m=r["radial_r_m"],
                                      total_charge_c=charge) for r in rows]
                self.matched(rows, expected, "electric_field_v_m potential_v", 2e-8)
                self.assertEqual(rows[0]["electric_field_v_m"], 0.)
                cross.check(run, {"profile": ("max_relative_profile_error", "<=", 2e-8)})

    def test_eddington_force_and_davenport_equilibrium(self):
        sim_id = "eddington_radiation_sweep"
        run, rows = self.observe(sim_id, 1.5, "eddington_ratio", .1, 1.5)
        limit = reference(sim_id)["eddington_luminosity_w"]
        # Independent acceleration reference: match luminosity, not the
        # default stellar luminosity against a dimensionless sweep.
        g = 6.67430e-11 * 1.98847e30 / (6.9634e8 ** 2)
        expected = [{"net_outward_accel_mps2":
                     -g * reference(sim_id, luminosity_w=r["eddington_ratio"] * limit)["effective_gravity_factor"]}
                    for r in rows]
        self.matched(rows, expected, "net_outward_accel_mps2")
        self.assertGreater(run["final_net_outward_accel_mps2"], 0.)

        sim_id = "davenport_co2_titration_sweep"
        _, rows = self.observe(sim_id, 60., "pco2_mmhg", 20., 80.)
        # Numerical root vs Henderson-Hasselbalch and independent buffer line;
        # this is a residual test, not an analytic titration trajectory.
        expected = [reference(sim_id, pco2_mmhg=r["pco2_mmhg"],
                              hco3_meq_l=r["hco3_meq_l"]) for r in rows]
        self.matched(rows, expected, "ph")
        self.invariant([r["hco3_meq_l"] + 21.5 * (r["ph"] - 7.4)
                        for r in rows], 24., 24.)
        self.assertGreater(rows[0]["ph"], rows[-1]["ph"])

    def test_exact_rk4_trajectories_and_conservation(self):
        for sim_id, duration, fields, opts in (
            ("autocatalytic_reaction_sim", 10., "conc_a_m conc_b_m",
             {"a0_m": .8, "b0_m": .2}),
            ("viscoelastic_maxwell_sim", 2., "stress_pa dissipated_energy_j_m3",
             {"initial_strain": .02}),
            ("crossed_eb_cycloid_sim", 5e-9, "x_m y_m", {"e_field_v_m": 800.}),
        ):
            errors = []
            for steps in (128, 256, 512):
                with self.subTest(system=sim_id, steps=steps):
                    _, rows = self.observe(sim_id, duration, "time_s", steps=steps, **opts)
                    expected = [reference(sim_id, time_s=r["time_s"], **opts) for r in rows]
                    errors.append(self.matched(rows, expected, fields,
                                               tolerance=2e-5 if steps == 128 else 2e-6))
                    if sim_id == "autocatalytic_reaction_sim":
                        self.invariant([r["conc_a_m"] + r["conc_b_m"] for r in rows], 1., 1.)
                    elif sim_id == "viscoelastic_maxwell_sim":
                        self.invariant([r["stress_pa"]**2 / 2e6 + r["dissipated_energy_j_m3"]
                                        for r in rows], 200., 200., 2e-8)
                    else:
                        self.invariant([.5 * 9.1093837015e-31 * (r["vx_mps"]**2 + r["vy_mps"]**2)
                                        - 1.602176634e-19 * 800. * r["y_m"] for r in rows],
                                       0., 9.1093837015e-31 * (800. / .01)**2, 1e-6)
            # Fourth-order convergence against independent references, not
            # just agreement between FFSS runs. Roundoff allowance is scaled.
            for coarse, fine in zip(errors, errors[1:]):
                self.assertLessEqual(fine, coarse / 6 + 1e-10, (sim_id, errors))

    def test_beer_lambert_and_windkessel_restricted_exact_solutions(self):
        sim_id = "beer_lambert_depth_profile"
        # FFSS calls its distance variable time_s, but the physical axis is cm.
        opts = {"incident_flux_w_m2": 80., "conc_mol_l": .0008}
        _, rows = self.observe(sim_id, 1., "time_s", **opts)
        expected = []
        for r in rows:
            ref = reference(sim_id, path_length_cm=r["time_s"], **opts)
            expected.append({"transmitted_flux_w_m2": 80. * ref["transmittance"],
                             "absorbed_flux_w_m2": ref["absorbed_flux_w_m2"]})
        self.matched(rows, expected, "transmitted_flux_w_m2 absorbed_flux_w_m2", 2e-8)
        self.invariant([r["transmitted_flux_w_m2"] + r["absorbed_flux_w_m2"]
                        for r in rows], 80., 80.)

        sim_id = "windkessel_cardiac_cycle_sim"
        for inflow in (0., 350.):
            with self.subTest(inflow=inflow):
                _, rows = self.observe(sim_id, .8, "time_s", peak_inflow_ml_s=inflow)
                self.invariant([1.5 * r["pressure_mmhg"] - r["inflow_volume_ml"]
                                + r["outflow_volume_ml"] for r in rows], 120., 120.)
                if inflow == 0.:
                    expected = [{"pressure_mmhg": reference(sim_id, time_s=r["time_s"],
                                 systolic_pressure_mmhg=80.)["diastolic_pressure_mmhg"]}
                                for r in rows]
                    self.matched(rows, expected, "pressure_mmhg", 2e-8)

    def test_coupled_pendulum_linear_model(self):
        sim_id = "coupled_pendulum_verlet"
        ref = reference(sim_id)
        # Exact normal modes of the LINEARIZED pendulum, not nonlinear sin(theta).
        errors = []
        for steps in (256, 512, 1024):
            run, rows = self.observe(sim_id, 4., "time_s", steps=steps)
            expected = []
            for r in rows:
                t = r["time_s"]
                a = .05 * math.cos(ref["omega_in_phase_rad_s"] * t)
                b = .05 * math.cos(ref["omega_anti_phase_rad_s"] * t)
                expected.append({"theta1_rad": a+b, "theta2_rad": a-b})
            errors.append(self.matched(rows, expected, "theta1_rad theta2_rad", 3e-3))
            cross.check(run, {"energy": ("max_energy_error", "<=", 1e-4)})
        for coarse, fine in zip(errors, errors[1:]):
            self.assertLessEqual(fine, coarse / 2.5 + 1e-9)

    def test_approximate_coriolis_and_steady_bergman(self):
        sim_id = "coriolis_deflection_sim"
        for latitude in (0., 35.6762, -35.6762):
            ref = reference(sim_id, latitude_deg=latitude)
            _, rows = self.observe(sim_id, ref["fall_time_s"], "time_s",
                                   latitude_deg=latitude)
            self.matched([{"east_deflection_m": rows[-1]["east_x_m"]}], [ref],
                         "east_deflection_m", 2e-7)
            self.invariant([.5 * sum(r[k]**2 for k in ("vx_mps", "vy_mps", "vz_mps"))
                            + 9.80665 * r["altitude_z_m"] for r in rows],
                           980.665, 980.665)
        sim_id = "bergman_glucose_insulin_sim"
        # Compare steady states only; not a closed form for transient glucose.
        _, rows = self.observe(sim_id, 800., "time_s", steps=1024)
        ref = reference(sim_id)
        expected = [{"glucose_mg_dl": ref["steady_glucose_mg_dl"],
                     "remote_insulin_per_min": ref["remote_insulin_action_per_min"]}]
        self.matched(rows[-1:], expected, "glucose_mg_dl remote_insulin_per_min", 2e-6)
        self.invariant([r["glucose_mg_dl"] + r["cleared_glucose_mg_dl"]
                        - .02 * 90. * r["time_s"] for r in rows], 220., 220.)

    def test_luria_renal_and_seir_distinct_contracts(self):
        sim_id = "luria_delbruck_growth_sim"
        # Poisson mutation EVENTS are not the number of descendant mutant
        # CELLS. Only population growth and the reference generation count
        # are common observables; do not claim a stochastic distribution test.
        _, rows = self.observe(sim_id, 4., "time_s", steps=512)
        total = [r["wildtype_cells"] + r["mutant_cells"] for r in rows]
        expected = [1000. * math.exp(r["time_s"]) for r in rows]
        self.matched([{"population": v} for v in total],
                     [{"population": v} for v in expected], "population", 1e-8)
        ref = reference(sim_id, n_final_cells=expected[-1], mutation_rate_per_div=1e-5)
        self.matched([{"generations": math.log2(total[-1] / total[0])}], [ref],
                     "generations", 1e-8)

        sim_id = "renal_clearance_washout_sim"
        # Clearance reference is instantaneous; constant clearance and a
        # well-mixed volume give an exponential washout in minutes (not s).
        clearance = reference(sim_id)["clearance_ml_min"]
        _, rows = self.observe(sim_id, 120., "time_s", clearance_ml_min=clearance)
        expected = [{"plasma_conc_mg_ml": .1 * math.exp(-clearance * r["time_s"] / 14000.)}
                    for r in rows]
        self.matched(rows, expected, "plasma_conc_mg_ml", 2e-8)
        self.invariant([14000. * r["plasma_conc_mg_ml"] + r["urine_solute_mg"]
                        for r in rows], 1400., 1400.)

        sim_id = "seir_epidemic_sim"
        # R0 and lambda are disease-free linearization, not the nonlinear
        # outbreak path. Large population + small seed keeps this early
        # observation interval in the linear regime; wait out the other mode.
        for beta in (.05, .5):
            ref = reference(sim_id, beta_per_day=beta)
            _, rows = self.observe(sim_id, 40., "time_s", beta_per_day=beta,
                                   population=1e10, steps=1024)
            self.invariant([sum(r[k] for k in ("susceptible", "exposed", "infected", "recovered"))
                            for r in rows], 1e10, 1e10)
            a, b = rows[-2:]
            growth = math.log(b["infected"] / a["infected"]) / (b["time_s"] - a["time_s"])
            self.matched([{"initial_growth_rate_per_day": growth}], [ref],
                         "initial_growth_rate_per_day", .02)
