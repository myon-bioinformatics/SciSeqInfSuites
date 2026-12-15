"""Five six-model waves after #245. Keep sweep laws, trajectories and limits distinct."""
import math
import unittest

import test_exam_science_cross_repo as cross
from ssislib.exam_science_catalog import solve_exam_reference as solve
from ssislib.math_primitives import MACHINE_EPS

# PythDRagoras uses ulp(1.0). Allow accumulated roundoff after normalization
# (up to 11 eps observed on the fixed grids under Python 3.12 and 3.15).
ROUND_OFF = 64 * MACHINE_EPS
RK4_TOL = 2e-10  # finite-step truncation for the default RC and damping grids

# SSIS ID, FFSS ID, sampled coordinate, default bounds, required observed fields.
CASES = (
    # induced_loop
    ("induced_loop_entry", "induced_loop_entry_sim",
     "time_s", 0.0, 0.05, "distance_entered_m speed_mps joule_heat_j"),
    ("gaussian_wavepacket_spread", "gaussian_wavepacket_sweep",
     "time_s", 0.0, 1e-12, "position_width_m uncertainty_product_j_s"),
    ("einstein_smoluchowski_diffusion", "brownian_msd_diffusion_sim",
     "time_s", 0.0, 1.0, "msd_m2"),
    ("cheng_prusoff_ic50", "competitive_ic50_titration_sweep",
     "inhibitor_nm", 0.0, 100.0, "fractional_occupancy relative_activity"),
    ("jeans_atmospheric_escape", "jeans_escape_temp_sweep",
     "exobase_temp_k", 200.0, 2000.0, "rms_speed_mps jeans_parameter"),
    # lapicque
    ("moseley_xray_law", "moseley_atomic_number_sweep",
     "atomic_number", 10.0, 40.0, "z_effective photon_energy_ev sqrt_frequency_hz_half"),
    ("otto_cycle_thermodynamics", "otto_compression_sweep",
     "compression_ratio", 2.0, 12.0, "thermal_efficiency net_work_j_mol t2_k"),
    ("thiem_aquifer_drawdown", "thiem_radial_drawdown_sweep",
     "radius_m", 0.2, 500.0, "head_m drawdown_m"),
    # doppler_einstein
    ("relativistic_doppler_redshift", "relativistic_doppler_sweep",
     "beta", 0.0, 0.9, "observed_wavelength_m redshift_z"),
    ("acid_base_titration_curve", "acid_base_titration_sweep",
     "base_volume_l", 0.0, 0.05, "ph"),
    ("luria_delbruck_fluctuation", "luria_delbruck_sweep",
     "final_cells", 1000000.0, 100000000.0, "p0_zero_fraction expected_events"),
    ("hill_muscle_contraction", "hill_muscle_force_velocity_sweep",
     "force_n", 0.0, 100.0, "velocity_mps power_w"),
    ("eyring_transition_state", "eyring_temperature_sweep",
     "temperature_k", 270.0, 380.0, "rate_constant_per_s delta_g_j_mol"),
    ("einstein_solid_heat_capacity", "einstein_heat_capacity_sweep",
     "temperature_k", 40.0, 1200.0, "heat_capacity_j_k dulong_petit_fraction"),
    # malus
    ("malus_polarizer_stack", "malus_polarizer_cascade_sweep",
     "num_polarizers", 1.0, 30.0, "transmittance transmitted_intensity"),
    ("dielectric_capacitor_insertion", "dielectric_insertion_sweep",
     "insertion_depth_m", 0.0, 0.1, "capacitance_f stored_energy_j"),
    ("scatchard_bivalent_binding", "scatchard_titration_sweep",
     "free_ligand_nm", 0.0, 100.0, "bound_ligand_nm fractional_saturation"),
    ("henderson_bicarbonate_buffer", "bicarbonate_pco2_sweep",
     "pco2_mmhg", 20.0, 80.0, "ph h_plus_nm"),
    ("thermal_wind_shear", "thermal_wind_altitude_sweep",
     "time_s", 0.0, 5000.0, "zonal_wind_mps"),
    ("fermi_dirac_occupation", "fermi_dirac_energy_sweep",
     "energy_ev", -0.2, 0.2, "occupation_probability"),
    # zeeman
    ("zeeman_spectral_splitting", "zeeman_magnetic_field_sweep",
     "b_field_t", 0.0, 5.0, "delta_energy_j"),
    ("quadratic_drag_fall", "quadratic_drag_fall_sim",
     "time_s", 0.0, 2.0, "distance_m speed_mps"),
    ("alveolar_ventilation_equation", "alveolar_ventilation_sweep",
     "alveolar_ventilation_l_min", 2.0, 10.0, "alveolar_pco2_mmhg alveolar_po2_mmhg"),
    ("rb_sr_isochron_dating", "rb_sr_isochron_sweep",
     "rb87_sr86_ratio", 0.0, 5.0, "sr87_sr86_ratio"),
    ("kleiber_metabolic_scaling", "kleiber_mass_scaling_sweep",
     "body_mass_kg", 0.01, 10000.0, "basal_metabolic_rate_w lifetime_heartbeats"),
)
# FFSS coordinate/field names that differ from the reference contract.
REFERENCE_KEYS = {
    "force_n": "load_force_n", "power_w": "mechanical_power_w",
    "velocity_mps": "contraction_velocity_mps", "expected_events": "expected_mutation_events",
    "sqrt_frequency_hz_half": "frequency_hz",
}


class FiveWaves(cross.ExamProvider, unittest.TestCase):
    def match(self, expected, actual, tolerance=ROUND_OFF):
        if cross._metrics.check_eps(tolerance, "tolerance") is None:
            raise ValueError("a comparison requires an explicit tolerance")
        scale = max(map(abs, expected)) or 1.
        error = cross.series_error([x / scale for x in expected], [x / scale for x in actual])
        cross.check({"error": error}, {"matched": ("error", "<=", tolerance)})
        return error

    def test_normalized_roundoff_boundary(self):
        for unit in (1., 2.**-100, 2.**100):
            expected = [0., unit]
            self.match(expected, [0., unit * (1 + ROUND_OFF)])
            with self.assertRaises(AssertionError):
                self.match(expected, [0., unit * math.nextafter(1 + ROUND_OFF, math.inf)])
        for invalid in (None, False, 0., -1., math.inf, math.nan):
            with self.subTest(tolerance=invalid), self.assertRaises(ValueError):
                self.match([0.], [0.], invalid)

    def sample(self, sim, axis, low, high, **params):
        run = self.generalized(sim, sample_count=9, **params)
        rows = run["samples"]
        self.assertEqual(len(rows), 9)
        xs = [r[axis] for r in rows]
        self.assertTrue(all(a < b for a, b in zip(xs, xs[1:])))
        self.match([low, high], [xs[0], xs[-1]])
        return run, rows

    def test_pointwise_laws_and_integrated_trajectories(self):
        self.assertEqual(len({case[0] for case in CASES}), 25)
        self.assertEqual(len({case[1] for case in CASES}), 25)
        for model, sim, axis, low, high, fields in CASES:
            with self.subTest(model=model):
                run, rows = self.sample(sim, axis, low, high)
                key = "altitude_m" if model == "thermal_wind_shear" else REFERENCE_KEYS.get(axis, axis)
                refs = []
                for row in rows:
                    x = row[axis]
                    if axis in ("num_polarizers", "atomic_number"):
                        self.assertEqual(int(x), x)
                        x = int(x)
                    refs.append(solve(model, **{key: x}))
                for field in fields.split():
                    expected = [r[REFERENCE_KEYS.get(field, field)] for r in refs]
                    if field == "sqrt_frequency_hz_half":
                        expected = list(map(math.sqrt, expected))
                    # Drag's reported invariant is actually a velocity residual.
                    tol = 2e-8 if model == "quadratic_drag_fall" else ROUND_OFF
                    self.match(expected, [r[field] for r in rows], tol)
                if model == "induced_loop_entry":
                    self.match([.4] * len(rows),
                               [.025*r["speed_mps"]**2 + r["joule_heat_j"] for r in rows])
                elif model == "otto_cycle_thermodynamics":
                    self.match([r["heat_in_j_mol"] - r["heat_out_j_mol"] for r in refs],
                               [r["net_work_j_mol"] for r in rows])
                elif model == "dielectric_capacitor_insertion":
                    self.match([r["pulling_force_n"] * r0[axis] for r, r0 in zip(refs, rows, strict=True)],
                               [r["stored_energy_j"] - rows[0]["stored_energy_j"] for r in rows])
                elif model == "thiem_aquifer_drawdown":
                    # The head law is affine in log(radius). Recover flux from FFSS observations.
                    flux = [2*math.pi*.005*(b["head_m"] - a["head_m"])/math.log(b[axis]/a[axis])
                            for a, b in zip(rows, rows[1:])]
                    self.match([.02] * (len(rows) - 1), flux)
                elif model == "acid_base_titration_curve":
                    # Both providers solve a root numerically. Check charge separately.
                    for r in rows:
                        h, v = 10**-r["ph"], r[axis]
                        self.assertAlmostEqual(h*(.025+v) + .1*v,
                                               1e-14/h*(.025+v) + .0025/(1+h*10**4.756), delta=1e-13)
                elif model == "hill_muscle_contraction":
                    self.match([refs[0]["max_power_w"]], [run["analytic_max_power_w"]])
                    self.assertLessEqual(run["peak_power_w"], refs[0]["max_power_w"] * (1 + ROUND_OFF))

    def test_equilibrium_between_samples(self):
        ref = solve("guyton_cardiac_equilibrium")
        run, rows = self.sample("guyton_venous_return_sweep", "pra_mmhg", 0., 7.)
        for field in ("equilibrium_pra_mmhg", "equilibrium_cardiac_output_l_min"):
            self.match([ref[field]], [run[field]])
        for r in rows:
            gap = r["venous_return_l_min"] - r["cardiac_output_l_min"]
            self.assertGreater(gap * (ref["equilibrium_pra_mmhg"] - r["pra_mmhg"]), 0.)

    def test_threshold_and_charge(self):
        for end in (.002, .005):
            ref = solve("lapicque_strength_duration", pulse_duration_s=end)
            current = ref["threshold_current_a"]
            for multiplier in (.9, 1.1):
                run, rows = self.sample("lapicque_membrane_excitation_sim", "time_s", 0., end,
                                        duration_s=end, stim_current_a=current*multiplier)
                self.assertEqual(run["reached_threshold"], float(multiplier > 1))
                self.match([multiplier*run["threshold_depolarization_v"]], [rows[-1]["depolarization_v"]], RK4_TOL)
                self.match([current*multiplier*r["time_s"] for r in rows],
                           [1e-10*r["depolarization_v"] + r["leak_charge_c"] for r in rows])

    def test_radiative_energy_and_decay(self):
        ref = solve("cyclotron_larmor_radiation")
        tau = ref["radiative_damping_tau_s"]
        _, rows = self.sample("cyclotron_radiation_damping_sim", "time_s", 0., tau, duration_s=tau)
        self.match([1e7*math.exp(-r["time_s"]/(2*tau)) for r in rows], [r["speed_mps"] for r in rows], RK4_TOL)
        self.match([ref["kinetic_energy_j"]]*len(rows),
                   [.5*9.1093837015e-31*r["speed_mps"]**2 + r["radiated_energy_j"] for r in rows], RK4_TOL)

    def test_steady_state_only(self):
        ref = solve("goldbeter_koshland_switch")["steady_state_w"]
        _, rows = self.sample("goldbeter_koshland_sim", "time_s", 0., 30.)
        self.assertTrue(all(0 <= r["modified_fraction"] <= 1 for r in rows))
        self.assertGreater(abs(rows[0]["modified_fraction"] - ref), .1)
        self.match([ref], [rows[-1]["modified_fraction"]], 1e-6)

    def test_rare_allele_approximation(self):
        # Compare the iterated frequency, never FFSS's echoed equilibrium formula.
        errors = []
        for mu in (1e-4, 1e-5):
            options = dict(mutation_rate=mu, selection_coeff=.25, dominance_h=.1)
            ref = solve("mutation_selection_balance", **options)["equilibrium_q"]
            _, rows = self.sample("mutation_selection_sim", "generation", 0., 2000.,
                                  steps=2000, **options)
            errors.append(self.match([ref], [rows[-1]["allele_q"]], .04))
        self.assertGreater(errors[1], 0.)
        self.assertLess(errors[1], errors[0]/5)

    def test_drag_refinement_and_corrupt_observations(self):
        errors = []
        for steps in (32, 64, 128):
            _, rows = self.sample("quadratic_drag_fall_sim", "time_s", 0., 2., steps=steps)
            expected = [solve("quadratic_drag_fall", time_s=r["time_s"])["speed_mps"] for r in rows]
            errors.append(self.match(expected, [r["speed_mps"] for r in rows], 1e-5))
        for coarse, fine in zip(errors, errors[1:]):
            self.assertLess(fine, coarse / 8)

        # Reversing one speed preserves kinetic energy and the Joule balance.
        _, rows = self.sample("induced_loop_entry_sim", "time_s", 0., .05)
        rows[4]["speed_mps"] *= -1
        self.match([.4]*9, [.025*r["speed_mps"]**2 + r["joule_heat_j"] for r in rows])
        expected = [solve("induced_loop_entry", time_s=r["time_s"])["speed_mps"] for r in rows]
        with self.assertRaises(AssertionError):
            self.match(expected, [r["speed_mps"] for r in rows])
