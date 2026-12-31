"""Unit tests for University of Tokyo / Kyoto University closed-form science references."""

import math
import unittest

from ssislib.adiabatic_piston_reference import adiabatic_piston_small_oscillation
from ssislib.allele_selection_reference import hardy_weinberg_selection_step
from ssislib.atmospheric_profile_reference import atmospheric_pressure_profile
from ssislib.autocatalytic_reaction_reference import autocatalytic_reaction_state
from ssislib.bouncing_ball_reference import bouncing_ball_totals
from ssislib.bragg_diffraction_reference import bragg_diffraction_angles
from ssislib.cart_pendulum_reference import cart_pendulum_small_oscillation
from ssislib.charged_particle_em_reference import charged_particle_cyclotron_drift
from ssislib.chemostat_reference import chemostat_steady_state
from ssislib.competitive_inhibition_reference import competitive_inhibition_rate
from ssislib.competitive_lotka_volterra_reference import competitive_lv_coexistence
from ssislib.conductor_rail_reference import (
    conductor_rail_capacitor,
    conductor_rail_resistor,
)
from ssislib.consecutive_reaction_reference import consecutive_reaction_state
from ssislib.coriolis_deflection_reference import coriolis_inertial_circle
from ssislib.coupled_modes_reference import coupled_modes_state
from ssislib.damped_driven_oscillator_reference import damped_driven_oscillator_steady
from ssislib.dielectric_capacitor_reference import dielectric_capacitor_force
from ssislib.doppler_shift_reference import doppler_observed_frequency
from ssislib.double_pendulum_reference import double_pendulum_small_modes
from ssislib.double_slit_reference import double_slit_fringes
from ssislib.eddy_brake_reference import eddy_brake_entry
from ssislib.elastic_wall_collisions_reference import elastic_wall_collisions_count
from ssislib.facilitated_transport_reference import facilitated_transport_flux
from ssislib.fermat_refraction_reference import snell_refraction_point
from ssislib.foucault_pendulum_reference import foucault_pendulum_precession
from ssislib.gene_expression_reference import gene_expression_state
from ssislib.genetic_toggle_reference import genetic_toggle_symmetric_fixed_point
from ssislib.hall_effect_reference import hall_voltage_equilibrium
from ssislib.heat_diffusion_1d_reference import heat_diffusion_1d_mode
from ssislib.henry_partition_reference import henry_partition_state
from ssislib.hill_kinetics_reference import hill_kinetics_rate
from ssislib.kepler_orbit_reference import kepler_orbit_elements
from ssislib.leaky_integrate_fire_reference import lif_firing_rate
from ssislib.logistic_growth_reference import logistic_growth_state
from ssislib.logistic_harvesting_reference import logistic_msy_equilibrium
from ssislib.magnetic_mirror_reference import magnetic_mirror_turning_point
from ssislib.michaelis_menten_reference import (
    michaelis_menten_state,
    michaelis_menten_time_to,
)
from ssislib.mutual_inductance_reference import mutual_inductance_lc_state
from ssislib.nernst_cell_reference import nernst_concentration_cell
from ssislib.osmotic_pressure_reference import osmotic_equilibrium_height
from ssislib.photoelectric_effect_reference import photoelectric_stopping_potential
from ssislib.planetary_energy_balance_reference import planetary_equilibrium_temperature
from ssislib.poiseuille_flow_reference import poiseuille_pipe_flow
from ssislib.predator_prey_reference import predator_prey_invariant
from ssislib.radiative_cooling_reference import radiative_cooling_linearized
from ssislib.reversible_reaction_reference import reversible_reaction_state
from ssislib.rl_transient_reference import rl_transient_state
from ssislib.rlc_circuit_reference import rlc_natural_response
from ssislib.rocket_ascent_reference import rocket_tsiolkovsky_burnout
from ssislib.rolling_incline_reference import rolling_incline_kinematics
from ssislib.rutherford_scattering_reference import rutherford_scattering_angle
from ssislib.second_order_reaction_reference import second_order_reaction_state
from ssislib.sir_epidemic_reference import sir_epidemic_thresholds
from ssislib.spin_precession_reference import spin_precession_state
from ssislib.stokes_settling_reference import stokes_settling_state
from ssislib.substrate_inhibition_reference import haldane_optimal_substrate
from ssislib.torsion_pendulum_reference import torsion_pendulum_state
from ssislib.two_body_spring_reference import two_body_spring_state
from ssislib.two_body_thermal_reference import two_body_thermal_state
from ssislib.two_stage_rc_reference import two_stage_rc_poles
from ssislib.van_der_pol_reference import van_der_pol_reference
from ssislib.vibrating_string_reference import vibrating_string_mode
from ssislib.viscous_projectile_reference import viscous_projectile_state
from ssislib.weak_acid_equilibrium_reference import weak_acid_ph
from ssislib.acoustic_pipe_reference import acoustic_pipe_harmonics
from ssislib.fitzhugh_nagumo_reference import fitzhugh_nagumo_nullcline_equilibrium
from ssislib.lorenz_convection_reference import lorenz_fixed_points
from ssislib.rabi_oscillation_reference import rabi_population_state
from ssislib.thermal_runaway_reference import semenov_critical_ambient
from ssislib.bateman_decay_reference import bateman_two_step_state
from ssislib.donnan_equilibrium_reference import donnan_equilibrium_state
from ssislib.shallow_water_shoaling_reference import shallow_water_wave_speed
from ssislib.single_slit_reference import single_slit_minima
from ssislib.van_der_waals_reference import van_der_waals_critical
from ssislib.brusselator_reference import brusselator_steady_state
from ssislib.vicsek_flocking_reference import vicsek_order_limits
from ssislib.geostrophic_adjustment_reference import geostrophic_equilibrium_state
from ssislib.langmuir_adsorption_reference import langmuir_adsorption_state
from ssislib.nonlinear_pendulum_reference import nonlinear_pendulum_period
from ssislib.plasma_oscillation_reference import plasma_frequency_state
from ssislib.acid_base_titration_reference import weak_acid_titration_point
from ssislib.isostatic_rebound_reference import isostatic_rebound_state
from ssislib.joule_radiative_reference import joule_radiative_steady
from ssislib.replicator_hawk_dove_reference import hawk_dove_equilibrium
from ssislib.ultracentrifuge_reference import ultracentrifuge_equilibrium
from ssislib.cytokine_receptor_reference import cytokine_receptor_steady_state
from ssislib.hemoglobin_bohr_reference import hemoglobin_bohr_saturation
from ssislib.immune_feedback_reference import immune_cytokine_steady_state
from ssislib.nephron_urea_reference import nephron_urea_steady_state
from ssislib.organ_system_reference import organ_network_steady_state
from ssislib.pharmacokinetics_reference import two_compartment_pk_state
# This shared test covers the frozen 80-model base catalog only; each
# wave's models are covered by that wave's own test file, so parallel
# waves never edit this file.
from ssislib.exam_science_catalog import (
    EXAM_REFERENCE_BASE_CATALOG as EXAM_REFERENCE_CATALOG,
    solve_exam_reference,
)


class TestExamScienceReferences(unittest.TestCase):
    def test_common_ion_solubility_preserves_small_positive_roots(self) -> None:
        for ksp, concentration in ((1e-22, 1.0), (1.8e-10, 0.01), (1e200, 1e250), (1e300, 0.0)):
            with self.subTest(ksp=ksp, concentration=concentration):
                out = solve_exam_reference(
                    "solubility_product_common_ion", ksp=ksp, common_ion_mol_l=concentration
                )
                solubility = out["solubility_mol_l"]
                self.assertGreater(solubility, 0.0)
                self.assertTrue(math.isclose(solubility * (solubility + concentration), ksp, rel_tol=1e-13))
                if not concentration:
                    self.assertEqual(solubility, out["pure_water_solubility_mol_l"])

    def test_two_body_spring_conservation_and_initial_state(self) -> None:
        s0 = two_body_spring_state(0.0)
        self.assertAlmostEqual(s0["x1_m"], 0.0, places=12)
        self.assertAlmostEqual(s0["x2_m"], 1.2, places=12)
        self.assertAlmostEqual(s0["v1_mps"], 3.0, places=12)
        self.assertAlmostEqual(s0["v2_mps"], 0.0, places=12)
        self.assertAlmostEqual(s0["v_cm_mps"], 1.0, places=12)

        s1 = two_body_spring_state(0.37)
        self.assertAlmostEqual(s1["total_energy_j"], s0["total_energy_j"], places=12)
        p0 = 1.0 * s0["v1_mps"] + 2.0 * s0["v2_mps"]
        p1 = 1.0 * s1["v1_mps"] + 2.0 * s1["v2_mps"]
        self.assertAlmostEqual(p1, p0, places=12)
        self.assertLessEqual(abs(s1["extension_m"]), s1["max_extension_m"] + 1e-12)

    def test_conductor_rail_resistor_energy_balance(self) -> None:
        res = conductor_rail_resistor(0.5)
        e0 = 0.5 * 0.2 * (5.0**2)
        self.assertAlmostEqual(
            res["kinetic_energy_j"] + res["joule_heat_j"], e0, places=12
        )
        self.assertGreater(res["tau_s"], 0.0)
        self.assertLess(res["velocity_mps"], 5.0)

    def test_conductor_rail_capacitor_energy_balance_and_terminal(self) -> None:
        res = conductor_rail_capacitor(0.5)
        e0 = 0.5 * 0.2 * (5.0**2)
        total = (
            res["kinetic_energy_j"]
            + res["capacitor_energy_j"]
            + res["joule_heat_j"]
        )
        self.assertAlmostEqual(total, e0, places=12)
        self.assertGreater(res["v_terminal_mps"], 0.0)
        self.assertLess(res["v_terminal_mps"], 5.0)

    def test_conductor_rail_capacitor_current_charge_and_joule_integral(self) -> None:
        for v0, resistance, capacitance in ((5., 2., .5), (2., 3., .8), (0., 2., .5)):
            bl = .5 * .4
            i0 = bl * v0 / resistance
            initial = conductor_rail_capacitor(0., v0_mps=v0,
                                               resistance_ohm=resistance, capacitance_f=capacitance)
            self.assertAlmostEqual(initial["current_a"], i0, places=14)
            self.assertEqual(initial["charge_c"], 0.)
            self.assertAlmostEqual(initial["velocity_mps"], v0, places=14)
            tau = initial["tau_s"]
            for t in (0., .1 * tau, tau, 3 * tau, 20 * tau):
                with self.subTest(v0=v0, resistance=resistance, capacitance=capacitance, t=t):
                    row = conductor_rail_capacitor(t, v0_mps=v0,
                                                   resistance_ohm=resistance, capacitance_f=capacitance)
                    self.assertAlmostEqual(row["current_a"],
                                           (bl * row["velocity_mps"] - row["charge_c"] / capacitance) / resistance,
                                           places=13)
                    self.assertAlmostEqual(row["current_a"], i0 * math.exp(-t / tau), places=13)
                    self.assertAlmostEqual(row["charge_c"], -i0 * tau * math.expm1(-t / tau), places=13)
                    self.assertAlmostEqual(row["joule_heat_j"],
                                           -.5 * resistance * i0**2 * tau * math.expm1(-2 * t / tau),
                                           places=13)

    def test_adiabatic_piston_small_oscillation(self) -> None:
        res = adiabatic_piston_small_oscillation(
            mass_kg=2.0, area_m2=0.01, p_eq_pa=1.0e5, x0_m=0.25, gamma=1.4
        )
        expected_k = 1.4 * 1.0e5 * 0.01 / 0.25
        expected_omega = math.sqrt(expected_k / 2.0)
        self.assertAlmostEqual(res["k_gas_n_per_m"], expected_k, places=9)
        self.assertAlmostEqual(res["omega_rad_s"], expected_omega, places=9)
        self.assertAlmostEqual(
            res["period_s"], 2.0 * math.pi / expected_omega, places=9
        )

    def test_michaelis_menten_time_to_and_state(self) -> None:
        t_half = michaelis_menten_time_to(0.5, s0=1.0, v_max=0.5, k_m=0.2)
        expected_t = ((1.0 - 0.5) + 0.2 * math.log(1.0 / 0.5)) / 0.5
        self.assertAlmostEqual(t_half, expected_t, places=12)

        state = michaelis_menten_state(t_half, s0=1.0, v_max=0.5, k_m=0.2)
        self.assertAlmostEqual(state["substrate"], 0.5, places=10)
        self.assertAlmostEqual(state["product"], 0.5, places=10)
        self.assertAlmostEqual(state["rate"], 0.5 * 0.5 / (0.2 + 0.5), places=10)

    def test_cart_pendulum_small_oscillation(self) -> None:
        res = cart_pendulum_small_oscillation(
            cart_mass_kg=2.0, bob_mass_kg=1.0, length_m=0.8, g_mps2=9.8
        )
        expected_omega = math.sqrt((3.0 * 9.8) / (2.0 * 0.8))
        self.assertAlmostEqual(res["omega_rad_s"], expected_omega, places=12)
        self.assertAlmostEqual(res["period_s"], 2.0 * math.pi / expected_omega, places=12)

    def test_rlc_natural_response_regimes_and_energy_balance(self) -> None:
        for resistance in (1.0, 4.0, 8.0):
            res = rlc_natural_response(
                0.75,
                resistance_ohm=resistance,
                inductance_h=1.0,
                capacitance_f=0.25,
                q0_c=2.0,
                i0_a=0.0,
                emf_v=1.5,
            )
            e0 = 0.5 * (2.0**2) / 0.25
            total = (
                float(res["capacitor_energy_j"])
                + float(res["inductor_energy_j"])
                + float(res["dissipated_energy_j"])
                - float(res["emf_work_j"])
            )
            self.assertAlmostEqual(total, e0, places=12)
        self.assertEqual(rlc_natural_response(0.1, resistance_ohm=1.0)["regime"], "underdamped")
        self.assertEqual(rlc_natural_response(0.1, resistance_ohm=4.0)["regime"], "critically_damped")
        self.assertEqual(rlc_natural_response(0.1, resistance_ohm=8.0)["regime"], "overdamped")

    def test_viscous_projectile_energy_and_terminal_velocity(self) -> None:
        res = viscous_projectile_state(1.2)
        e0 = 0.5 * 1.0 * (10.0**2 + 12.0**2)
        total = res["kinetic_energy_j"] + res["potential_energy_j"] + res["drag_dissipated_j"]
        self.assertAlmostEqual(total, e0, places=12)
        self.assertAlmostEqual(res["v_terminal_mps"], 9.8 / 0.2, places=12)

    def test_consecutive_reaction_mass_balance_and_equal_rates(self) -> None:
        res = consecutive_reaction_state(1.5, a0=2.0, k1=0.8, k2=0.3)
        self.assertAlmostEqual(res["a"] + res["b"] + res["c"], 2.0, places=12)
        res_eq = consecutive_reaction_state(1.0, a0=2.0, k1=0.5, k2=0.5)
        self.assertAlmostEqual(res_eq["a"] + res_eq["b"] + res_eq["c"], 2.0, places=12)
        self.assertAlmostEqual(res_eq["b"], 2.0 * 0.5 * 1.0 * math.exp(-0.5), places=12)

    def test_logistic_growth_and_inflection(self) -> None:
        res = logistic_growth_state(0.0, n0=10.0, r=0.6, carrying_capacity=100.0)
        self.assertAlmostEqual(res["population"], 10.0, places=12)
        t_inf = res["t_inflection_s"]
        res_inf = logistic_growth_state(t_inf, n0=10.0, r=0.6, carrying_capacity=100.0)
        self.assertAlmostEqual(res_inf["population"], 50.0, places=10)

    def test_negative_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            two_body_spring_state(-0.1)
        with self.assertRaises(ValueError):
            two_body_spring_state(0.1, m1_kg=0.0)
        with self.assertRaises(ValueError):
            two_body_spring_state(float("nan"))
        with self.assertRaises(ValueError):
            conductor_rail_resistor(0.1, b_tesla=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            conductor_rail_capacitor(0.1, capacitance_f=-1.0)
        with self.assertRaises(ValueError):
            adiabatic_piston_small_oscillation(gamma=1.0)
        with self.assertRaises(ValueError):
            michaelis_menten_time_to(1.5, s0=1.0)
        with self.assertRaises(ValueError):
            michaelis_menten_state(-1.0)
        with self.assertRaises(ValueError):
            cart_pendulum_small_oscillation(cart_mass_kg=0.0)
        with self.assertRaises(ValueError):
            rlc_natural_response(-0.1)
        with self.assertRaises(ValueError):
            viscous_projectile_state(0.5, drag_coeff=0.0)
        with self.assertRaises(ValueError):
            consecutive_reaction_state(0.5, k1=0.0)
        with self.assertRaises(ValueError):
            logistic_growth_state(0.5, carrying_capacity=-10.0)
        with self.assertRaises(ValueError):
            damped_driven_oscillator_steady(4.0, damping_newtons_times_seconds_per_meter=0.0, stiffness_newtons_per_meter=16.0, mass_kg=1.0)
        with self.assertRaises(ValueError):
            charged_particle_cyclotron_drift(0.5, bz_tesla=0.0)
        with self.assertRaises(ValueError):
            kepler_orbit_elements(v_perp0_mps=2.0)
        with self.assertRaises(ValueError):
            predator_prey_invariant(prey=0.0)
        with self.assertRaises(ValueError):
            two_body_thermal_state(1.0, conductance_w_per_k=0.0)

    def test_damped_driven_oscillator_steady(self) -> None:
        res = damped_driven_oscillator_steady(4.0, mass_kg=1.0, damping_newtons_times_seconds_per_meter=0.4, stiffness_newtons_per_meter=16.0, drive_force_n=2.0)
        self.assertAlmostEqual(res["omega0_rad_s"], 4.0, places=12)
        self.assertAlmostEqual(res["amplitude_m"], 2.0 / (0.4 * 4.0), places=12)
        self.assertAlmostEqual(res["phase_lag_rad"], math.pi / 2.0, places=12)
        self.assertAlmostEqual(res["q_factor"], 10.0, places=12)
        for key in ("spring_k", "damping_c"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                damped_driven_oscillator_steady(**{key: 1.0})
        for key, value in (("stiffness_newtons_per_meter", 0.0),
                           ("damping_newtons_times_seconds_per_meter", -1.0)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                damped_driven_oscillator_steady(**{key: value})

    def test_charged_particle_cyclotron_drift_work_energy(self) -> None:
        res = charged_particle_cyclotron_drift(1.25)
        k0 = 0.5 * 1.0 * (1.0**2 + 0.0**2 + 0.5**2)
        self.assertAlmostEqual(res["kinetic_energy_j"] - res["electric_work_j"], k0, places=12)
        self.assertAlmostEqual(res["v_drift_x_mps"], 0.5, places=12)

    def test_kepler_orbit_elements(self) -> None:
        res = kepler_orbit_elements(mu_m3_s2=1.0, r0_m=1.0, v_perp0_mps=1.2)
        self.assertLess(res["specific_energy_j_per_kg"], 0.0)
        self.assertGreater(res["eccentricity"], 0.0)
        self.assertLess(res["eccentricity"], 1.0)
        self.assertAlmostEqual(res["r_periapsis_m"], 1.0, places=12)

    def test_predator_prey_invariant(self) -> None:
        res = predator_prey_invariant()
        self.assertAlmostEqual(res["prey_eq"], 20.0, places=12)
        self.assertAlmostEqual(res["predator_eq"], 10.0, places=12)

    def test_two_body_thermal_state_and_entropy(self) -> None:
        res = two_body_thermal_state(5.0)
        self.assertAlmostEqual(res["t_eq_k"], 320.0, places=12)
        self.assertAlmostEqual(100.0 * res["t1_k"] + 200.0 * res["t2_k"], 100.0 * 360.0 + 200.0 * 300.0, places=9)
        self.assertGreater(res["entropy_production_j_per_k"], 0.0)

    def test_coupled_modes_conservation_and_frequencies(self) -> None:
        s0 = coupled_modes_state(0.0)
        s1 = coupled_modes_state(1.23)
        self.assertAlmostEqual(s1["total_energy_j"], s0["total_energy_j"], places=12)
        self.assertAlmostEqual(s0["omega_sym_rad_s"], 4.0, places=12)
        self.assertAlmostEqual(s0["omega_anti_rad_s"], math.sqrt(18.0), places=12)

    def test_mutual_inductance_lc_conservation(self) -> None:
        s0 = mutual_inductance_lc_state(0.0)
        s1 = mutual_inductance_lc_state(0.85)
        self.assertAlmostEqual(s1["total_energy_j"], s0["total_energy_j"], places=12)
        with self.assertRaises(ValueError):
            mutual_inductance_lc_state(0.1, inductance_h=1.0, mutual_m_h=1.0)

    def test_atmospheric_profile_isothermal_and_lapse(self) -> None:
        iso = atmospheric_pressure_profile(5000.0, lapse_rate_k_per_m=0.0)
        lapse = atmospheric_pressure_profile(5000.0, lapse_rate_k_per_m=0.0065)
        self.assertLess(iso["pressure_pa"], 101325.0)
        self.assertLess(lapse["pressure_pa"], iso["pressure_pa"])
        with self.assertRaises(ValueError):
            atmospheric_pressure_profile(50000.0, lapse_rate_k_per_m=0.0065)

    def test_reversible_reaction_equilibrium(self) -> None:
        res = reversible_reaction_state(2.0, a0=1.0, b0=0.0, kf=0.6, kr=0.2)
        self.assertAlmostEqual(res["a"] + res["b"], 1.0, places=12)
        self.assertAlmostEqual(res["k_eq"], 3.0, places=12)

    def test_sir_epidemic_thresholds(self) -> None:
        res = sir_epidemic_thresholds()
        self.assertAlmostEqual(res["r0"], 4.0, places=12)
        self.assertAlmostEqual(res["s_peak_threshold"], 250.0, places=12)
        self.assertGreater(res["peak_infected"], 10.0)

    def test_double_pendulum_small_modes(self) -> None:
        res = double_pendulum_small_modes()
        self.assertAlmostEqual(res["omega_low_rad_s"], math.sqrt(9.8 * (2.0 - math.sqrt(2.0))), places=11)
        self.assertAlmostEqual(res["omega_high_rad_s"], math.sqrt(9.8 * (2.0 + math.sqrt(2.0))), places=11)

    def test_rutherford_scattering_angle(self) -> None:
        res = rutherford_scattering_angle(k_c=1.0, mass_kg=1.0, v_inf_mps=2.0, impact_param_m=0.5)
        self.assertAlmostEqual(res["scattering_angle_rad"], 2.0 * math.atan2(0.25, 0.5), places=12)
        self.assertGreater(res["eccentricity"], 1.0)

    def test_second_order_reaction_equal_and_unequal(self) -> None:
        res_eq = second_order_reaction_state(2.0, a0=1.0, b0=1.0, k=0.5)
        self.assertAlmostEqual(res_eq["a"], 0.5, places=12)
        res_un = second_order_reaction_state(2.0, a0=1.0, b0=1.5, k=0.4)
        self.assertAlmostEqual(res_un["a"] + res_un["c"], 1.0, places=12)
        self.assertAlmostEqual(res_un["b"] + res_un["c"], 1.5, places=12)

    def test_radiative_cooling_linearized(self) -> None:
        res = radiative_cooling_linearized()
        self.assertGreater(res["radiative_conductance_w_per_k"], 0.0)
        self.assertGreater(res["tau_linear_s"], 0.0)

    def test_lif_firing_rate(self) -> None:
        res = lif_firing_rate()
        self.assertGreater(res["firing_rate_hz"], 0.0)
        sub_th = lif_firing_rate(i_ext_a=0.5e-9)
        self.assertEqual(sub_th["firing_rate_hz"], 0.0)

    def test_van_der_pol_reference(self) -> None:
        res = van_der_pol_reference(mu=2.0)
        self.assertAlmostEqual(res["small_amplitude_growth_rate"], 1.0, places=12)
        self.assertAlmostEqual(res["limit_cycle_amplitude"], 2.0, places=12)

    def test_bouncing_ball_totals(self) -> None:
        res = bouncing_ball_totals(height_m=5.0, restitution=0.8, g_mps2=9.8)
        self.assertGreater(res["total_stopping_time_s"], res["first_fall_time_s"])
        self.assertGreater(res["total_distance_m"], 5.0)
        with self.assertRaises(ValueError):
            bouncing_ball_totals(restitution=1.0)

    def test_autocatalytic_reaction_state(self) -> None:
        res = autocatalytic_reaction_state(2.0, a0=1.0, b0=0.05, k=0.8)
        self.assertAlmostEqual(res["a"] + res["b"], 1.05, places=12)
        self.assertGreater(res["t_peak_rate_s"], 0.0)

    def test_planetary_equilibrium_temperature(self) -> None:
        res = planetary_equilibrium_temperature()
        self.assertGreater(res["t_eq_k"], res["t_bare_k"])
        self.assertGreater(res["tau_linear_s"], 0.0)

    def test_gene_expression_state(self) -> None:
        res = gene_expression_state(5.0)
        self.assertAlmostEqual(res["mrna_steady"], 4.0, places=12)
        self.assertAlmostEqual(res["protein_steady"], 60.0, places=12)
        self.assertGreater(res["protein"], 0.0)

    def test_elastic_wall_collisions_count(self) -> None:
        res = elastic_wall_collisions_count(big_mass_kg=100.0, small_mass_kg=1.0, v0_mps=1.0)
        self.assertEqual(res["collision_count"], 31)

    def test_vibrating_string_mode(self) -> None:
        res = vibrating_string_mode(1, num_masses=16)
        self.assertGreater(res["omega_continuum_rad_s"], res["omega_discrete_rad_s"])
        self.assertGreater(res["wave_speed_mps"], 0.0)

    def test_spin_precession_state(self) -> None:
        res = spin_precession_state(1.0)
        norm = math.sqrt(res["mx"] ** 2 + res["my"] ** 2 + res["mz"] ** 2)
        self.assertAlmostEqual(norm, 1.0, places=12)

    def test_hill_kinetics_rate(self) -> None:
        res = hill_kinetics_rate(0.5, v_max=1.0, k_half=0.5, hill_n=2.0)
        self.assertAlmostEqual(res["fractional_saturation"], 0.5, places=12)
        self.assertAlmostEqual(res["rate"], 0.5, places=12)

    def test_chemostat_steady_state(self) -> None:
        res = chemostat_steady_state()
        self.assertFalse(res["is_washout"])
        self.assertGreater(float(res["x_steady"]), 0.0)
        wash = chemostat_steady_state(dilution_rate=0.9)
        self.assertTrue(wash["is_washout"])
        self.assertEqual(wash["x_steady"], 0.0)

    def test_photoelectric_stopping_potential(self) -> None:
        res = photoelectric_stopping_potential(wavelength_nm=250.0, work_function_ev=2.3)
        self.assertTrue(res["emitted"])
        self.assertGreater(float(res["stopping_voltage_v"]), 2.0)

    def test_heat_diffusion_1d_mode(self) -> None:
        res = heat_diffusion_1d_mode(100.0)
        self.assertLess(res["peak_temperature_k"], 100.0)
        self.assertGreater(res["tau_s"], 0.0)

    def test_dielectric_capacitor_force(self) -> None:
        res = dielectric_capacitor_force()
        self.assertGreater(res["capacitance_f"], 0.0)
        self.assertAlmostEqual(res["force_const_v_n"], res["force_const_q_n"], places=12)

    def test_competitive_inhibition_rate(self) -> None:
        res = competitive_inhibition_rate(0.5)
        self.assertGreater(res["k_m_apparent"], 0.2)
        self.assertLess(res["activity_ratio"], 1.0)

    def test_rocket_tsiolkovsky_burnout(self) -> None:
        res = rocket_tsiolkovsky_burnout()
        self.assertAlmostEqual(res["burn_time_s"], 40.0, places=12)
        self.assertGreater(res["burnout_velocity_mps"], 3000.0)
        self.assertGreater(res["burnout_altitude_m"], 40000.0)

    def test_coriolis_inertial_circle(self) -> None:
        res = coriolis_inertial_circle(3600.0)
        self.assertAlmostEqual(res["speed_mps"], 10.0, places=12)
        self.assertGreater(res["inertial_period_s"], 0.0)

    def test_doppler_observed_frequency(self) -> None:
        res = doppler_observed_frequency()
        self.assertGreater(res["f_approach_hz"], 440.0)
        self.assertLess(res["f_recede_hz"], 440.0)

    def test_eddy_brake_entry(self) -> None:
        res = eddy_brake_entry()
        self.assertTrue(res["passes_through"])
        self.assertGreater(float(res["joule_heat_j"]), 0.0)
        stop = eddy_brake_entry(v0_mps=0.1)
        self.assertFalse(stop["passes_through"])

    def test_weak_acid_ph(self) -> None:
        res = weak_acid_ph(concentration_m=0.1, k_a=1.8e-5)
        self.assertGreater(res["ph"], 2.5)
        self.assertLess(res["ph"], 3.5)

    def test_hardy_weinberg_selection_step(self) -> None:
        res = hardy_weinberg_selection_step(0.1)
        self.assertGreater(res["delta_p"], 0.0)
        self.assertAlmostEqual(res["heterozygosity"], 0.18, places=12)

    def test_rolling_incline_kinematics(self) -> None:
        res = rolling_incline_kinematics(shape_factor=0.5)
        self.assertAlmostEqual(res["acceleration_mps2"], 9.8 * 0.5 / 1.5, places=12)
        self.assertAlmostEqual(res["rotational_ke_j"], 0.5 * res["translational_ke_j"], places=12)

    def test_rl_transient_state(self) -> None:
        res = rl_transient_state(0.05)
        self.assertAlmostEqual(
            res["inductor_energy_j"] + res["joule_heat_j"], res["emf_work_j"], places=12
        )

    def test_rl_transient_preserves_short_time_dissipation(self) -> None:
        t = 1e-10
        res = rl_transient_state(t)
        # Leading terms from i(t) = V/L * t + O(t^2) at zero initial current.
        self.assertTrue(math.isclose(res["current_a"], 24.0 * t, rel_tol=2e-9))
        self.assertTrue(math.isclose(res["joule_heat_j"], 10.0 * 24.0**2 * t**3 / 3.0,
                                     rel_tol=2e-9))
        self.assertTrue(math.isclose(res["emf_work_j"], 12.0 * 24.0 * t**2 / 2.0,
                                     rel_tol=2e-9))
        reverse = rl_transient_state(0.05, i0_a=-1.2)
        initial_energy = 0.5 * 0.5 * 1.2**2
        self.assertGreater(reverse["joule_heat_j"], 0.0)
        self.assertAlmostEqual(initial_energy + reverse["emf_work_j"],
                               reverse["inductor_energy_j"] + reverse["joule_heat_j"], places=12)

    def test_snell_refraction_point(self) -> None:
        res = snell_refraction_point()
        self.assertLess(res["snell_residual"], 1e-12)
        self.assertGreater(res["theta1_rad"], res["theta2_rad"])

    def test_henry_partition_state(self) -> None:
        res = henry_partition_state(2.0)
        self.assertAlmostEqual(2.0 * res["c_gas"] + 1.0 * res["c_liq"], 2.0, places=12)

    def test_logistic_msy_equilibrium(self) -> None:
        res = logistic_msy_equilibrium(r=0.8, carrying_capacity=1000.0, harvest_rate=0.4)
        self.assertAlmostEqual(float(res["yield_steady"]), float(res["msy_yield"]), places=12)
        self.assertFalse(res["is_overfished"])

    def test_torsion_pendulum_state(self) -> None:
        res = torsion_pendulum_state(0.5)
        e0 = 0.5 * 0.2 * (0.5**2)
        self.assertAlmostEqual(
            float(res["rotational_ke_j"]) + float(res["torsional_pe_j"]) + float(res["dissipated_energy_j"]),
            e0,
            places=12,
        )
        self.assertEqual(res["regime"], "underdamped")

    def test_two_stage_rc_poles(self) -> None:
        res = two_stage_rc_poles()
        self.assertGreater(res["rate_fast_per_s"], res["rate_slow_per_s"])
        self.assertGreater(res["tau_slow_s"], res["tau_fast_s"])

    def test_stokes_settling_state(self) -> None:
        res = stokes_settling_state(0.05)
        self.assertGreater(res["velocity_mps"], 0.0)
        self.assertLess(res["velocity_mps"], res["v_terminal_mps"])

    def test_nernst_concentration_cell(self) -> None:
        res = nernst_concentration_cell()
        self.assertGreater(res["e_cell_v"], 0.0)
        self.assertLess(res["delta_g_j_per_mol"], 0.0)

    def test_facilitated_transport_flux(self) -> None:
        res = facilitated_transport_flux()
        self.assertGreater(res["net_flux"], 0.0)
        eq = facilitated_transport_flux(c_out=1.0, c_in=1.0)
        self.assertAlmostEqual(eq["net_flux"], 0.0, places=12)

    def test_bragg_diffraction_angles(self) -> None:
        res = bragg_diffraction_angles()
        self.assertEqual(res["max_observable_order"], 3)
        self.assertEqual(len(res["angles_deg"]), 3)

    def test_magnetic_mirror_turning_point(self) -> None:
        res = magnetic_mirror_turning_point()
        self.assertAlmostEqual(res["critical_mirror_ratio"], 4.0, places=12)
        self.assertAlmostEqual(res["z_turn_m"], math.sqrt(3.0 / 4.0), places=12)

    def test_osmotic_equilibrium_height(self) -> None:
        res = osmotic_equilibrium_height()
        self.assertGreater(res["osmotic_pressure_pa"], 400000.0)
        self.assertGreater(res["equilibrium_height_m"], 40.0)

    def test_poiseuille_pipe_flow(self) -> None:
        res = poiseuille_pipe_flow()
        self.assertAlmostEqual(res["v_max_mps"], 2.0 * res["v_avg_mps"], places=12)
        self.assertGreater(res["flow_rate_m3_s"], 0.0)

    def test_genetic_toggle_symmetric_fixed_point(self) -> None:
        res = genetic_toggle_symmetric_fixed_point()
        self.assertTrue(res["is_bistable"])
        self.assertGreater(float(res["repression_slope"]), 1.0)

    def test_foucault_pendulum_precession(self) -> None:
        res = foucault_pendulum_precession()
        self.assertGreater(res["precession_period_s"], 86400.0)
        self.assertGreater(res["hourly_rotation_deg"], 0.0)

    def test_hall_voltage_equilibrium(self) -> None:
        res = hall_voltage_equilibrium()
        self.assertGreater(res["hall_voltage_v"], 0.0)
        self.assertGreater(res["drift_velocity_mps"], 0.0)

    def test_double_slit_fringes(self) -> None:
        res = double_slit_fringes()
        self.assertAlmostEqual(res["missing_order_ratio"], 5.0, places=12)
        self.assertGreater(res["first_diffraction_min_m"], res["fringe_spacing_m"])

    def test_haldane_optimal_substrate(self) -> None:
        res = haldane_optimal_substrate()
        self.assertAlmostEqual(res["s_optimal"], math.sqrt(0.4), places=12)
        self.assertLess(res["v_optimal"], 1.0)

    def test_competitive_lv_coexistence(self) -> None:
        res = competitive_lv_coexistence()
        self.assertTrue(res["stable_coexistence"])
        self.assertGreater(float(res["n1_steady"]), 0.0)
        self.assertGreater(float(res["n2_steady"]), 0.0)

    def test_lorenz_convection_reference(self) -> None:
        res = lorenz_fixed_points()
        self.assertTrue(res["is_beyond_hopf"])
        self.assertAlmostEqual(
            float(res["phase_space_divergence"]),
            -(10.0 + 1.0 + 8.0 / 3.0),
            places=9,
        )
        self.assertGreater(float(res["x_convective_star"]), 0.0)
        self.assertGreater(float(res["z_convective_star"]), 0.0)

    def test_acoustic_pipe_reference(self) -> None:
        open_pipe = acoustic_pipe_harmonics(open_ends=2, max_mode=3)
        self.assertGreater(float(open_pipe["effective_length_m"]), 0.5)
        freqs = open_pipe["frequencies_hz"]
        self.assertAlmostEqual(float(freqs[1]), 2.0 * float(open_pipe["fundamental_hz"]), places=9)
        self.assertAlmostEqual(float(freqs[2]), 3.0 * float(open_pipe["fundamental_hz"]), places=9)
        closed_pipe = acoustic_pipe_harmonics(open_ends=1, max_mode=2)
        self.assertAlmostEqual(
            float(closed_pipe["frequencies_hz"][1]),
            3.0 * float(closed_pipe["fundamental_hz"]),
            places=9,
        )

    def test_rabi_oscillation_reference(self) -> None:
        res = rabi_population_state(1.0)
        self.assertAlmostEqual(float(res["p_excited"]) + float(res["p_ground"]), 1.0, places=12)
        self.assertGreater(float(res["p_excited_max"]), 0.0)
        self.assertLessEqual(float(res["p_excited"]), float(res["p_excited_max"]) + 1e-12)

    def test_thermal_runaway_reference(self) -> None:
        res = semenov_critical_ambient()
        self.assertGreater(float(res["delta_t_crit_k"]), 0.0)
        self.assertAlmostEqual(
            float(res["critical_temp_k"]),
            350.0 + float(res["delta_t_crit_k"]),
            places=9,
        )

    def test_fitzhugh_nagumo_reference(self) -> None:
        res = fitzhugh_nagumo_nullcline_equilibrium()
        self.assertTrue(res["is_oscillatory"])
        self.assertGreater(float(res["jacobian_trace"]), 0.0)
        self.assertAlmostEqual(
            float(res["w_star"]),
            (float(res["v_star"]) + 0.7) / 0.8,
            places=9,
        )

    def test_bateman_decay_reference(self) -> None:
        res = bateman_two_step_state(2.0)
        self.assertAlmostEqual(
            float(res["n_a"]) + float(res["n_b"]) + float(res["n_c"]),
            float(res["total"]),
            places=9,
        )
        self.assertGreater(float(res["t_peak_b_s"]), 0.0)
        eq_res = bateman_two_step_state(2.0, lambda_a=0.4, lambda_b=0.4)
        self.assertAlmostEqual(float(eq_res["t_peak_b_s"]), 2.5, places=9)

    def test_single_slit_reference(self) -> None:
        res = single_slit_minima()
        self.assertEqual(len(res["positions_m"]), 3)
        self.assertAlmostEqual(float(res["central_lobe_width_m"]), 2.0 * float(res["positions_m"][0]), places=12)

    def test_van_der_waals_reference(self) -> None:
        res = van_der_waals_critical()
        self.assertAlmostEqual(float(res["critical_compressibility"]), 0.375, places=12)
        self.assertGreater(float(res["pressure_pa"]), 0.0)

    def test_donnan_equilibrium_reference(self) -> None:
        res = donnan_equilibrium_state()
        self.assertAlmostEqual(
            float(res["m_in_mol_l"]) * float(res["a_in_mol_l"]),
            0.01,
            places=12,
        )
        self.assertGreater(float(res["donnan_ratio"]), 1.0)
        self.assertLess(float(res["donnan_potential_v"]), 0.0)

    def test_shallow_water_reference(self) -> None:
        res = shallow_water_wave_speed()
        self.assertGreater(float(res["deep_speed_mps"]), float(res["shelf_speed_mps"]))
        self.assertAlmostEqual(float(res["shoaling_factor"]), 100.0**0.25, places=9)

    def test_nonlinear_pendulum_reference(self) -> None:
        res = nonlinear_pendulum_period(theta0_rad=1.2)
        self.assertGreater(float(res["period_ratio"]), 1.05)
        self.assertGreater(float(res["initial_energy_j"]), 0.0)

    def test_plasma_oscillation_reference(self) -> None:
        res = plasma_frequency_state(0.0)
        self.assertGreater(float(res["plasma_omega_rad_s"]), 1.0e9)
        self.assertGreater(float(res["debye_length_m"]), 0.0)
        self.assertAlmostEqual(float(res["displacement_m"]), 1.0e-4, places=12)

    def test_langmuir_adsorption_reference(self) -> None:
        res = langmuir_adsorption_state(1.0)
        self.assertAlmostEqual(float(res["theta_eq"]), 0.8, places=12)
        self.assertGreater(float(res["theta"]), 0.0)
        self.assertLess(float(res["theta"]), 0.8)

    def test_brusselator_reference(self) -> None:
        res = brusselator_steady_state(a_conc=1.0, b_conc=3.0)
        self.assertTrue(res["is_oscillatory"])
        self.assertAlmostEqual(float(res["b_hopf"]), 2.0, places=12)
        self.assertAlmostEqual(float(res["y_star"]), 3.0, places=12)

    def test_vicsek_flocking_reference(self) -> None:
        res = vicsek_order_limits(particle_count=120, box_length_m=4.0, interaction_radius_m=1.0, noise_width_rad=0.4)
        self.assertAlmostEqual(float(res["disordered_rms_order_parameter"]), 1.0 / math.sqrt(120.0), places=12)
        self.assertAlmostEqual(float(res["disordered_mean_order_parameter"]), math.sqrt(math.pi / 480.0), places=12)
        self.assertAlmostEqual(float(res["global_order_parameter"]), math.sin(0.2) / 0.2, places=12)
        self.assertAlmostEqual(float(res["number_density_m2"]), 7.5, places=12)
        self.assertAlmostEqual(float(res["mean_neighbour_count"]), 1.0 + 119.0 * math.pi / 16.0, places=12)
        self.assertFalse(res["is_globally_coupled"])
        # ノイズなしは完全整列、ノイズ最大は無秩序（有限 N の rms は 1/sqrt(N) に一致）
        calm = vicsek_order_limits(noise_width_rad=0.0, interaction_radius_m=4.0)
        self.assertEqual(float(calm["global_order_parameter"]), 1.0)
        self.assertEqual(float(calm["global_rms_order_parameter"]), 1.0)
        self.assertTrue(calm["is_globally_coupled"])
        self.assertAlmostEqual(float(calm["mean_neighbour_count"]), 120.0, places=12)
        wild = vicsek_order_limits(noise_width_rad=2.0 * math.pi)
        self.assertAlmostEqual(float(wild["global_order_parameter"]), 0.0, places=12)
        self.assertAlmostEqual(
            float(wild["global_rms_order_parameter"]), float(wild["disordered_rms_order_parameter"]), places=12)
        # ノイズが大きいほど揃わない。N を増やすと rms は極限値へ上から近づく
        levels = [float(vicsek_order_limits(noise_width_rad=eta)["global_order_parameter"]) for eta in (0.0, 1.0, 3.0, 5.0)]
        self.assertEqual(levels, sorted(levels, reverse=True))
        small = vicsek_order_limits(particle_count=120, noise_width_rad=3.0)
        large = vicsek_order_limits(particle_count=12000, noise_width_rad=3.0)
        self.assertGreater(float(small["global_rms_order_parameter"]), float(large["global_rms_order_parameter"]))
        self.assertGreater(float(large["global_rms_order_parameter"]), float(large["global_order_parameter"]))
        for kwargs in (
            {"particle_count": 0}, {"particle_count": 1.5}, {"particle_count": True}, {"box_length_m": 0.0},
            {"interaction_radius_m": -1.0}, {"noise_width_rad": -0.1}, {"noise_width_rad": 7.0},
            {"noise_width_rad": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                vicsek_order_limits(**kwargs)

    def test_vicsek_periodic_neighbour_area(self) -> None:
        # Uniform minimum-image displacement in the unit square.
        # At r=1/sqrt(3), four circular caps have angle pi/6.
        for radius, fraction, global_coupling in (
            (0.5, math.pi / 4.0, False),
            (1.0 / math.sqrt(3.0), math.pi / 9.0 + 1.0 / math.sqrt(3.0), False),
            (math.sqrt(0.5), 1.0, True),
            (1.0, 1.0, True),
        ):
            with self.subTest(radius=radius):
                res = vicsek_order_limits(
                    particle_count=101, box_length_m=1.0, interaction_radius_m=radius)
                self.assertAlmostEqual(res["mean_neighbour_count"], 1.0 + 100.0 * fraction, places=12)
                self.assertEqual(res["is_globally_coupled"], global_coupling)
        self.assertLess(
            vicsek_order_limits(box_length_m=1.0, interaction_radius_m=0.6)["mean_neighbour_count"],
            120.0,
        )

    def test_geostrophic_adjustment_reference(self) -> None:
        res = geostrophic_equilibrium_state(latitude_deg=35.0)
        self.assertGreater(float(res["coriolis_f_rad_s"]), 0.0)
        self.assertGreater(float(res["rossby_radius_m"]), 1.0e5)
        self.assertGreater(float(res["inertial_period_s"]), 36000.0)

    def test_ultracentrifuge_reference(self) -> None:
        res = ultracentrifuge_equilibrium(3600.0)
        self.assertGreater(float(res["radius_m"]), 0.05)
        self.assertGreater(float(res["equilibrium_conc_ratio"]), 1.0)

    def test_joule_radiative_reference(self) -> None:
        res = joule_radiative_steady()
        self.assertAlmostEqual(float(res["joule_power_w"]), 40.0, places=9)
        self.assertGreater(float(res["steady_temp_k"]), 300.0)
        self.assertGreater(float(res["linearized_tau_s"]), 0.0)

    def test_acid_base_titration_reference(self) -> None:
        half = weak_acid_titration_point(12.5)
        self.assertAlmostEqual(float(half["ph"]), float(half["pka"]), delta=0.02)
        eq = weak_acid_titration_point(25.0)
        self.assertGreater(float(eq["ph"]), 7.0)
        self.assertLess(float(eq["charge_residual"]), 1e-12)

    def test_hawk_dove_reference(self) -> None:
        res = hawk_dove_equilibrium(resource_value_v=4.0, fighting_cost_c=6.0)
        self.assertAlmostEqual(float(res["ess_hawk_freq"]), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(float(res["ess_hawk_freq"]) + float(res["ess_dove_freq"]), 1.0, places=12)

    def test_isostatic_rebound_reference(self) -> None:
        res = isostatic_rebound_state(1.2e11)
        self.assertAlmostEqual(
            float(res["depression_m"]),
            float(res["initial_depression_m"]) * math.exp(-1.0),
            places=9,
        )

    def test_nephron_urea_reference(self) -> None:
        res = nephron_urea_steady_state()
        self.assertAlmostEqual(float(res["urea_clearance_l_per_min"]), 0.06, places=12)
        self.assertAlmostEqual(float(res["plasma_urea_mmol_per_l"]), 5.0, places=12)
        self.assertGreater(float(res["medullary_recycle_flux_mmol_per_min"]), 0.0)

    def test_cytokine_receptor_reference(self) -> None:
        tight = cytokine_receptor_steady_state(k_off=0.2)
        loose = cytokine_receptor_steady_state(k_off=1.0)
        self.assertGreater(
            float(loose["free_cytokine_if_receptor_cleared"]),
            float(tight["free_cytokine_if_receptor_cleared"]),
        )
        self.assertLess(float(loose["receptor_occupancy"]), float(tight["receptor_occupancy"]))

    def test_pharmacokinetics_reference(self) -> None:
        res = two_compartment_pk_state(0.0)
        self.assertAlmostEqual(float(res["central_mg"]), 100.0, places=12)
        self.assertAlmostEqual(float(res["peripheral_mg"]), 0.0, places=12)
        self.assertAlmostEqual(float(res["auc_total_mg_h"]), 100.0 / 0.3, places=9)

    def test_immune_feedback_reference(self) -> None:
        res = immune_cytokine_steady_state()
        self.assertGreater(float(res["cytokine_steady"]), 0.0)
        self.assertGreater(float(res["effector_steady"]), 0.0)

    def test_hemoglobin_bohr_reference(self) -> None:
        normal = hemoglobin_bohr_saturation(40.0, ph=7.4)
        acidic = hemoglobin_bohr_saturation(40.0, ph=7.2)
        self.assertGreater(float(acidic["p50_mmhg"]), float(normal["p50_mmhg"]))
        self.assertLess(float(acidic["saturation"]), float(normal["saturation"]))

    def test_organ_network_reference(self) -> None:
        res = organ_network_steady_state()
        self.assertGreater(float(res["plasma_amount"]), 0.0)
        self.assertAlmostEqual(
            float(res["total_production_rate"]),
            float(res["total_clearance_rate"]),
            places=9,
        )

    def test_generalized_exam_reference_catalog(self) -> None:
        self.assertEqual(len(EXAM_REFERENCE_CATALOG), 80)
        for sys_id in EXAM_REFERENCE_CATALOG:
            with self.subTest(system_id=sys_id):
                out = solve_exam_reference(sys_id)
                self.assertTrue(all(math.isfinite(float(v)) for v in out.values()))

        self.assertAlmostEqual(
            float(solve_exam_reference("atwood_machine", incline_deg=90.0)["acceleration_mps2"]),
            9.80665 / 5.0,
            places=9,
        )
        self.assertAlmostEqual(
            float(solve_exam_reference("wheatstone_bridge_balance")["is_balanced"]),
            1.0,
            places=9,
        )
        self.assertAlmostEqual(
            float(solve_exam_reference("elastic_head_on_collision")["ke_loss_j"]),
            0.0,
            places=9,
        )
        self.assertAlmostEqual(
            float(solve_exam_reference("dna_melting_curve")["melting_temp_k"]),
            350.0,
            places=9,
        )
        self.assertGreater(
            float(solve_exam_reference("moist_adiabatic_foehn")["foehn_warming_c"]),
            0.0,
        )
        self.assertAlmostEqual(
            float(solve_exam_reference("ac_rlc_resonance")["resonance_omega_rad_s"]),
            1000.0,
            places=9,
        )
        self.assertLess(
            float(solve_exam_reference("relativistic_constant_force")["beta"]),
            1.0,
        )
        self.assertLess(
            float(solve_exam_reference("goldman_hodgkin_katz_potential")["membrane_potential_mv"]),
            -50.0,
        )
        self.assertAlmostEqual(
            float(solve_exam_reference("rigid_body_rolling_energy")["translational_fraction"]),
            2.0 / 3.0,
            places=9,
        )
        self.assertGreater(
            float(solve_exam_reference("ross_macdonald_vector")["r0"]),
            1.0,
        )
        gh = solve_exam_reference("two_layer_greenhouse", emissivity=1.0)
        self.assertGreater(float(gh["surface_temp_k"]), float(gh["lower_atm_temp_k"]))
        self.assertGreater(float(gh["lower_atm_temp_k"]), float(gh["upper_atm_temp_k"]))

        self.assertAlmostEqual(
            float(solve_exam_reference("rc_filter_frequency_response")["gain"]),
            1.0 / math.sqrt(2.0),
            places=12,
        )
        self.assertGreater(
            float(solve_exam_reference("ekman_spiral_transport")["ekman_mass_transport_kg_m_s"]),
            0.0,
        )
        self.assertAlmostEqual(
            float(solve_exam_reference("planck_blackbody_radiation")["wien_peak_wavelength_m"]),
            2.897771955e-3 / 5778.0,
            places=12,
        )
        self.assertGreater(
            float(solve_exam_reference("torricelli_tank_drain")["drain_time_s"]),
            0.0,
        )
        self.assertGreater(
            float(solve_exam_reference("morphogen_gradient_french_flag")["decay_length_um"]),
            0.0,
        )
        self.assertGreater(
            float(solve_exam_reference("crustal_geotherm_radiogenic")["temperature_k"]),
            288.0,
        )
        couette = solve_exam_reference("couette_viscous_flow")
        self.assertAlmostEqual(float(couette["shear_stress_pa"]), 0.1, places=9)
        self.assertAlmostEqual(float(couette["volume_flux_m2_s"]), 0.005, places=9)
        grating = solve_exam_reference("diffraction_grating_orders")
        self.assertAlmostEqual(float(grating["diffraction_angle_rad"]), math.asin(0.5), places=9)
        self.assertAlmostEqual(float(grating["resolving_power"]), 2000.0, places=9)
        vib = solve_exam_reference("diatomic_harmonic_vibrations")
        self.assertGreater(float(vib["frequency_hz"]), 1.0e13)
        self.assertGreater(float(vib["zero_point_energy_ev"]), 0.05)
        pk = solve_exam_reference("repeated_dosing_pk")
        self.assertGreater(float(pk["accumulation_ratio"]), 1.0)
        self.assertGreater(float(pk["steady_peak_mg"]), float(pk["steady_trough_mg"]))
        wf = solve_exam_reference("wright_fisher_heterozygosity")
        self.assertLess(float(wf["expected_heterozygosity"]), 0.5)
        self.assertAlmostEqual(
            float(wf["expected_heterozygosity"]) / 0.5 + float(wf["inbreeding_coeff"]),
            1.0,
            places=12,
        )
        roche = solve_exam_reference("roche_limit_tidal")
        self.assertGreater(float(roche["fluid_roche_limit_m"]), float(roche["rigid_roche_limit_m"]))
        decay = solve_exam_reference("radioactive_decay_chain")
        self.assertAlmostEqual(float(decay["total_n"]), 1000.0, places=9)
        self.assertGreater(float(decay["daughter_peak_time_s"]), 0.0)
        decay_eq = solve_exam_reference("radioactive_decay_chain", lambda1_per_s=0.02, lambda2_per_s=0.02)
        self.assertAlmostEqual(float(decay_eq["total_n"]), 1000.0, places=9)
        bragg = solve_exam_reference("bragg_xray_diffraction")
        self.assertGreater(float(bragg["bragg_angle_rad"]), 0.0)
        self.assertGreater(float(bragg["min_tube_voltage_v"]), 1000.0)
        donnan = solve_exam_reference("donnan_membrane_equilibrium")
        self.assertGreater(float(donnan["donnan_ratio"]), 1.0)
        self.assertLess(float(donnan["membrane_potential_v"]), 0.0)
        self.assertGreater(float(donnan["osmotic_excess_pa"]), 0.0)
        lv = solve_exam_reference("lotka_volterra_competition")
        self.assertEqual(float(lv["coexistence_feasible"]), 1.0)
        self.assertGreater(float(lv["eq_n1"]), 0.0)
        self.assertGreater(float(lv["eq_n2"]), 0.0)
        jc = solve_exam_reference("jukes_cantor_evolution")
        self.assertAlmostEqual(float(jc["p_same"]) + float(jc["p_diff"]), 1.0, places=12)
        self.assertAlmostEqual(float(jc["jukes_cantor_distance"]), 0.2, places=12)
        rail = solve_exam_reference("magnetic_rail_braking")
        self.assertGreater(float(rail["terminal_speed_mps"]), float(rail["speed_mps"]))
        self.assertGreater(float(rail["joule_power_w"]), 0.0)
        damped = solve_exam_reference("damped_harmonic_oscillator")
        self.assertLess(float(damped["damping_ratio_zeta"]), 1.0)
        self.assertLess(float(damped["mechanical_energy_j"]), 0.5 * 16.0 * 0.01)
        damped_crit = solve_exam_reference("damped_harmonic_oscillator", damping_c_n_s_m=8.0)
        self.assertAlmostEqual(float(damped_crit["damping_ratio_zeta"]), 1.0, places=12)
        damped_over = solve_exam_reference("damped_harmonic_oscillator", damping_c_n_s_m=12.0)
        self.assertGreater(float(damped_over["damping_ratio_zeta"]), 1.0)
        sb = solve_exam_reference("stefan_boltzmann_cooling")
        self.assertGreater(float(sb["cooling_time_s"]), 0.0)
        self.assertGreater(float(sb["initial_power_w"]), float(sb["target_power_w"]))
        dop = solve_exam_reference("doppler_acoustic_shift")
        self.assertGreater(float(dop["observed_freq_hz"]), 440.0)
        chemo = solve_exam_reference("chemostat_monod_growth")
        self.assertGreater(float(chemo["steady_biomass_g_l"]), 0.0)
        self.assertGreater(float(chemo["washout_dilution_per_h"]), 0.2)
        pcr = solve_exam_reference("pcr_amplification_kinetics")
        self.assertGreater(float(pcr["exponential_copies"]), 1.0e8)
        self.assertGreater(float(pcr["ct_cycle"]), 0.0)
        atm = solve_exam_reference("hydrostatic_barometric_atmosphere")
        self.assertLess(float(atm["pressure_pa"]), 101325.0)
        self.assertGreater(float(atm["scale_height_m"]), 8000.0)
        brew = solve_exam_reference("brewster_fresnel_optics")
        self.assertLess(float(brew["reflectance_p"]), 1e-12)
        self.assertGreater(float(brew["reflectance_s"]), 0.1)
        vent = solve_exam_reference("bernoulli_venturi_flow")
        self.assertAlmostEqual(float(vent["velocity2_mps"]), 6.0, places=9)
        self.assertGreater(float(vent["dynamic_pressure_drop_pa"]), 10000.0)
        muon = solve_exam_reference("relativistic_muon_decay")
        self.assertGreater(float(muon["lorentz_gamma"]), 10.0)
        self.assertGreater(float(muon["survival_fraction_rel"]), float(muon["survival_fraction_classical"]))
        bv = solve_exam_reference("butler_volmer_kinetics")
        self.assertGreater(float(bv["net_current_a_m2"]), 0.0)
        bv_eq = solve_exam_reference("butler_volmer_kinetics", overpotential_v=0.0)
        self.assertAlmostEqual(float(bv_eq["net_current_a_m2"]), 0.0, places=12)
        dogma = solve_exam_reference("central_dogma_expression")
        self.assertAlmostEqual(float(dogma["mrna_steady_state"]), 25.0, places=9)
        self.assertAlmostEqual(float(dogma["protein_steady_state"]), 5000.0, places=9)
        omori = solve_exam_reference("omori_seismic_epicenter")
        self.assertGreater(float(omori["epicenter_distance_m"]), 100000.0)
        self.assertAlmostEqual(float(omori["s_travel_time_s"]) - float(omori["p_travel_time_s"]), 12.0, places=9)
        pipe = solve_exam_reference("acoustic_pipe_resonance")
        self.assertGreater(float(pipe["frequency_hz"]), 90.0)
        self.assertGreater(float(pipe["effective_length_m"]), 0.85)
        skin = solve_exam_reference("em_skin_depth")
        self.assertGreater(float(skin["skin_depth_m"]), 0.0)
        self.assertLess(float(skin["skin_depth_m"]), 1e-3)
        qbt = solve_exam_reference("quantum_barrier_tunneling")
        self.assertAlmostEqual(float(qbt["transmission_prob"]) + float(qbt["reflection_prob"]), 1.0, places=12)
        self.assertGreater(float(qbt["transmission_prob"]), 0.0)
        collig = solve_exam_reference("colligative_solution_properties")
        self.assertAlmostEqual(float(collig["freezing_depression_k"]), 1.86, places=9)
        self.assertLess(float(collig["vapor_pressure_pa"]), 3169.0)
        cyto = solve_exam_reference("cytokine_receptor_kinetics")
        self.assertAlmostEqual(float(cyto["kd_apparent_nm"]), 12.0, places=9)
        self.assertGreater(float(cyto["fractional_occupancy"]), 0.0)
        allee = solve_exam_reference("allee_population_threshold")
        self.assertEqual(float(allee["is_persistent"]), 1.0)
        self.assertGreater(float(allee["initial_rate_per_yr"]), 0.0)
        motor = solve_exam_reference("dc_motor_back_emf")
        self.assertGreater(float(motor["steady_angular_speed_rad_s"]), float(motor["angular_speed_rad_s"]))
        self.assertGreater(float(motor["back_emf_v"]), 0.0)
        fp = solve_exam_reference("fabry_perot_etalon")
        self.assertAlmostEqual(float(fp["transmission"]) + float(fp["reflectance"]), 1.0, places=12)
        self.assertGreater(float(fp["finesse_exact"]), 10.0)
        self.assertGreater(fp["finesse_approx"], fp["finesse_exact"])
        vh = solve_exam_reference("vant_hoff_equilibrium")
        self.assertLess(float(vh["delta_g0_j_mol"]), 0.0)
        self.assertGreater(float(vh["k_eq"]), 1.0)
        gmap = solve_exam_reference("genetic_map_recombination")
        self.assertGreater(float(gmap["kosambi_recomb_fraction"]), float(gmap["haldane_recomb_fraction"]))
        fick = solve_exam_reference("fick_cardiac_oxygen_uptake")
        self.assertAlmostEqual(float(fick["vo2_ml_min"]), 250.0, places=9)
        self.assertAlmostEqual(float(fick["extraction_ratio"]), 0.25, places=9)
        hohm = solve_exam_reference("hohmann_orbital_transfer")
        self.assertGreater(float(hohm["total_delta_v_mps"]), 3000.0)
        self.assertGreater(float(hohm["transfer_time_s"]), 10000.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("unknown_system")
        with self.assertRaises(ValueError):
            solve_exam_reference("thin_lens_optics", focal_length_m=0.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("dna_melting_curve", delta_h_j_per_mol=100.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("friedmann_flat_cosmos", omega_m=1.2)
        with self.assertRaises(ValueError):
            solve_exam_reference("two_layer_greenhouse", emissivity=1.5)
        with self.assertRaises(ValueError):
            solve_exam_reference("ekman_spiral_transport", latitude_deg=0.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("torricelli_tank_drain", orifice_area_m2=2.0, tank_area_m2=1.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("diffraction_grating_orders", order_m=5)
        with self.assertRaises(ValueError):
            solve_exam_reference("wright_fisher_heterozygosity", h0=1.2)
        with self.assertRaises(ValueError):
            solve_exam_reference("bragg_xray_diffraction", order_n=5)
        with self.assertRaises(ValueError):
            solve_exam_reference("magnetic_rail_braking", incline_deg=95.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("doppler_acoustic_shift", source_speed_mps=350.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("hydrostatic_barometric_atmosphere", altitude_m=50000.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("relativistic_muon_decay", beta=1.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("omori_seismic_epicenter", vp_mps=3000.0, vs_mps=3700.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("quantum_barrier_tunneling", particle_energy_ev=6.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("allee_population_threshold", allee_threshold_a=1200.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("fabry_perot_etalon", reflectivity=1.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("hohmann_orbital_transfer", r1_m=7.0e6, r2_m=7.0e6)



class FabryPerotReferenceTests(unittest.TestCase):
    def test_absolute_half_maximum_domain_and_approximation(self):
        boundary = 1.0 / (3.0 + 2.0 * math.sqrt(2.0))
        for reflectivity in (0.0, 0.1, math.nextafter(boundary, 0.0)):
            with self.subTest(reflectivity=reflectivity):
                ref = solve_exam_reference("fabry_perot_etalon", reflectivity=reflectivity)
                self.assertEqual(ref["half_maximum_defined"], 0.0)
                self.assertNotIn("finesse_exact", ref)
                self.assertNotIn("fwhm_hz", ref)
                self.assertNotIn("fwhm_spacing_m", ref)
        at = solve_exam_reference("fabry_perot_etalon", reflectivity=boundary)
        self.assertEqual(at["half_maximum_defined"], 1.0)
        self.assertAlmostEqual(at["finesse_exact"], 1.0, places=12)
        self.assertEqual(at["fwhm_hz"], at["free_spectral_range_hz"])
        self.assertEqual(at["fwhm_spacing_m"], at["spacing_period_m"])
        above = solve_exam_reference("fabry_perot_etalon", reflectivity=math.nextafter(boundary, 1.0))
        self.assertGreater(above["finesse_exact"], 1.0)
        ref = solve_exam_reference("fabry_perot_etalon", reflectivity=0.2)
        self.assertAlmostEqual(ref["finesse_approx"], 1.7562036827601815, places=12)
        self.assertAlmostEqual(ref["finesse_exact"], 1.4187762687605225, places=12)
        self.assertNotIn("finesse", ref)
        errors = []
        for reflectivity in (0.2, 0.5, 0.9, 0.99):
            ref = solve_exam_reference("fabry_perot_etalon", reflectivity=reflectivity)
            errors.append(ref["finesse_approx"] / ref["finesse_exact"] - 1)
        self.assertTrue(all(a > b > 0 for a, b in zip(errors, errors[1:])))

    def test_oblique_frequency_width_and_half_peak(self):
        for angle in (0.0, 30.0, 60.0):
            for reflectivity in (0.2, 0.9, 0.99):
                with self.subTest(angle=angle, reflectivity=reflectivity):
                    wavelength, index = 5e-7, 1.5
                    period = wavelength / (2 * index * math.cos(math.radians(angle)))
                    d = 4 * period
                    options = dict(reflectivity=reflectivity, wavelength_m=wavelength,
                                   refractive_index=index, incidence_deg=angle)
                    ref = solve_exam_reference("fabry_perot_etalon", cavity_spacing_m=d, **options)
                    self.assertAlmostEqual(ref["transmission"], 1.0, places=12)
                    self.assertAlmostEqual(ref["free_spectral_range_hz"] / (299792458.0 / (4 * wavelength)), 1.0, places=12)
                    self.assertAlmostEqual(ref["spacing_period_m"] / period, 1.0, places=12)
                    self.assertAlmostEqual(ref["fwhm_spacing_m"] / period,
                                           ref["fwhm_hz"] / ref["free_spectral_range_hz"], places=12)
                    half_width = ref["fwhm_spacing_m"] / 2
                    for sign in (-1, 1):
                        half = solve_exam_reference("fabry_perot_etalon", cavity_spacing_m=d + sign * half_width, **options)
                        self.assertAlmostEqual(half["transmission"], 0.5, places=10)
        for options in ({"reflectivity": -0.1}, {"reflectivity": 1.0},
                        {"reflectivity": float("nan")}, {"reflectivity": True},
                        {"incidence_deg": -1.0}, {"incidence_deg": 90.0},
                        {"incidence_deg": float("inf")}, {"incidence_deg": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                solve_exam_reference("fabry_perot_etalon", **options)


    def test_fixed_spacing_oblique_width_scales_with_internal_angle(self):
        options = dict(reflectivity=0.2, refractive_index=1.5,
                       wavelength_m=5e-7, cavity_spacing_m=1e-3)
        normal = solve_exam_reference("fabry_perot_etalon", **options)
        for angle in (30.0, 60.0, 80.0):
            oblique = solve_exam_reference("fabry_perot_etalon", incidence_deg=angle, **options)
            for field in ("free_spectral_range_hz", "fwhm_hz",
                          "spacing_period_m", "fwhm_spacing_m"):
                with self.subTest(angle=angle, field=field):
                    self.assertAlmostEqual(oblique[field] / normal[field],
                                           1 / math.cos(math.radians(angle)), places=12)
            self.assertEqual(oblique["finesse_exact"], normal["finesse_exact"])
            self.assertEqual(oblique["finesse_approx"], normal["finesse_approx"])


class SpectralReferenceTests(unittest.TestCase):
    def test_rlc_half_power_is_not_half_current(self):
        for resistance in (1.0, 10.0, 100.0):
            options = {"resistance_ohm": resistance}
            ref = solve_exam_reference("ac_rlc_resonance", **options)
            lo, hi = ref["half_power_lower_rad_s"], ref["half_power_upper_rad_s"]
            omega = ref["resonance_omega_rad_s"]
            self.assertLess(lo, omega)
            self.assertLess(omega, hi)
            self.assertAlmostEqual(hi - lo, ref["half_power_bandwidth_rad_s"], places=10)
            self.assertAlmostEqual(lo * hi / omega**2, 1.0, places=12)
            self.assertAlmostEqual(omega / ref["half_power_bandwidth_rad_s"], ref["quality_factor"])
            for edge in (lo, hi):
                at = solve_exam_reference("ac_rlc_resonance", drive_omega_rad_s=edge, **options)
                self.assertAlmostEqual(at["current_rms_a"] / ref["current_rms_a"], 1 / math.sqrt(2), places=12)

    def test_grating_max_order_excludes_grazing(self):
        for pitch, expected in ((2e-6, 3), (2.1e-6, 4), (1.99e-6, 3)):
            with self.subTest(pitch=pitch):
                ref = solve_exam_reference("diffraction_grating_orders", grating_pitch_m=pitch, order_m=expected)
                self.assertEqual(ref["max_observable_order"], expected)
                with self.assertRaises(ValueError):
                    solve_exam_reference("diffraction_grating_orders", grating_pitch_m=pitch, order_m=expected + 1)


class LapicqueCyclotronWaveTests(unittest.TestCase):
    def test_lapicque_short_pulse_has_finite_threshold_and_charge(self):
        system = "lapicque_strength_duration"
        short = solve_exam_reference(system, pulse_duration_s=1e-20)
        self.assertTrue(math.isfinite(short["threshold_current_a"]))
        # For d/tau near zero, charge approaches rheobase_current * tau.
        self.assertTrue(math.isclose(short["threshold_charge_c"], 5e-12, rel_tol=1e-14))
        with self.assertRaisesRegex(ValueError, "pulse duration is too small"):
            solve_exam_reference(system, pulse_duration_s=1e-40, membrane_tau_s=1e300)

    def test_wave_models_registered_and_accurate(self):
        lap = solve_exam_reference("lapicque_strength_duration", pulse_duration_s=0.005 * math.log(2.0))
        self.assertAlmostEqual(lap["chronaxie_s"], 0.005 * math.log(2.0), places=12)
        self.assertAlmostEqual(lap["rheobase_ratio"], 2.0, places=9)

        mos = solve_exam_reference("moseley_xray_law", atomic_number=29)
        self.assertAlmostEqual(mos["z_effective"], 28.0, places=9)
        self.assertGreater(mos["photon_energy_ev"], 7900.0)
        self.assertLess(mos["wavelength_m"], 2.0e-10)

        otto = solve_exam_reference("otto_cycle_thermodynamics", compression_ratio=8.0, gamma=1.4)
        self.assertAlmostEqual(otto["thermal_efficiency"], 1.0 - 8.0 ** (-0.4), places=12)
        self.assertAlmostEqual(otto["net_work_j_mol"], otto["heat_in_j_mol"] - otto["heat_out_j_mol"], places=9)

        msb = solve_exam_reference("mutation_selection_balance", mutation_rate=1.0e-5, selection_coeff=0.25, dominance_h=0.0)
        self.assertAlmostEqual(msb["equilibrium_q"], math.sqrt(1.0e-5 / 0.25), places=12)
        self.assertAlmostEqual(msb["genetic_load"], 1.0e-5, places=12)

        thiem = solve_exam_reference("thiem_aquifer_drawdown", radius_m=50.0, outer_radius_m=500.0)
        self.assertGreater(thiem["head_m"], 18.0)
        self.assertGreater(thiem["drawdown_m"], 0.0)

        cyc = solve_exam_reference("cyclotron_larmor_radiation", b_field_t=1.5, speed_mps=1.0e7)
        self.assertGreater(cyc["cyclotron_omega_rad_s"], 1.0e11)
        self.assertGreater(cyc["larmor_power_w"], 0.0)
        self.assertGreater(cyc["radiative_damping_tau_s"], 0.0)

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("lapicque_strength_duration", {"pulse_duration_s": 0.0}),
            ("moseley_xray_law", {"atomic_number": 1, "screening_constant": 1.0}),
            ("moseley_xray_law", {"n_lower": 2, "n_upper": 2}),
            ("otto_cycle_thermodynamics", {"compression_ratio": 1.0}),
            ("mutation_selection_balance", {"mutation_rate": 0.3, "selection_coeff": 0.2}),
            ("thiem_aquifer_drawdown", {"radius_m": 0.1, "well_radius_m": 0.2}),
            ("cyclotron_larmor_radiation", {"speed_mps": 3.0e8}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
