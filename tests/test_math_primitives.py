import math
import unittest

from ssislib import math_primitives as mp
from ssislib.consecutive_reaction_reference import consecutive_reaction_state
from ssislib.double_pendulum_reference import double_pendulum_small_modes
from ssislib.nonlinear_pendulum_reference import nonlinear_pendulum_period
from ssislib.pendulum_wall_reference import impact_speed


class MathPrimitivesTests(unittest.TestCase):
    def test_symmetric_harmonics_small_transfer_and_decoupling(self):
        from ssislib.coupled_modes_reference import coupled_modes_state
        from ssislib.mutual_inductance_reference import mutual_inductance_lc_state

        # The second coordinate first responds at order t**2 (or t**3
        # for an initial velocity). Direct subtraction gives zero here.
        t = 1e-10
        spring = coupled_modes_state(t)
        self.assertTrue(math.isclose(spring["x2_m"], t*t / 2, rel_tol=1e-13))
        self.assertTrue(math.isclose(spring["v2_mps"], t, rel_tol=1e-13))
        moving = coupled_modes_state(t, x1_0_m=0., v1_0_mps=1.)
        self.assertTrue(math.isclose(moving["x2_m"], t**3 / 6, rel_tol=1e-13))
        lc = mutual_inductance_lc_state(t)
        self.assertTrue(math.isclose(lc["q2_c"], 5*t*t / 6, rel_tol=1e-13))
        for t in (0., 0.23, 1., 1e3):
            single = mp.harmonic_state(1e-20, -2e-20, 4., t)
            uncoupled = coupled_modes_state(t, coupling_k=0., x2_0_m=1e-20, v2_0_mps=-2e-20)
            self.assertEqual((uncoupled["x2_m"], uncoupled["v2_mps"]), single)
            lc = mutual_inductance_lc_state(t, mutual_m_h=0., q2_0_c=1e-20)
            self.assertEqual(lc["q2_c"], 1e-20 * math.cos(2 * t))

    def test_mutual_inductance_energy_at_strong_coupling(self):
        from ssislib.mutual_inductance_reference import mutual_inductance_lc_state

        for inductance in (1., 1.5):
            mutual = math.nextafter(inductance, 0.)
            quarter = math.pi * math.sqrt((inductance - mutual) * 0.25) / 2
            for t in (0., quarter, 0.123, 1., 10.):
                state = mutual_inductance_lc_state(t, inductance_h=inductance, mutual_m_h=mutual)
                self.assertAlmostEqual(state["total_energy_j"], 8., delta=1e-13)
            with self.assertRaises(ValueError):
                mutual_inductance_lc_state(0., inductance_h=inductance, mutual_m_h=inductance)

    def test_rotation_with_constant_forcing(self):
        from ssislib.charged_particle_em_reference import charged_particle_cyclotron_drift

        self.assertEqual(mp.integrate_clockwise_rotation_2d(1., 2., 0., 3., ax=2., ay=-4.),
                         (12., -12., 7., -10.))
        for b in (-1e-20, 1e-20):
            particle = charged_particle_cyclotron_drift(1., bz_tesla=b)
            self.assertEqual((particle["x_m"], particle["vx_mps"]), (1., 1.))
            self.assertEqual((particle["y_m"], particle["vy_mps"]), (0.5, 1.))
            self.assertAlmostEqual(particle["kinetic_energy_j"] - 0.625, particle["electric_work_j"])
            x, y, vx, vy = mp.integrate_clockwise_rotation_2d(0., 0., b, 1., ay=1.)
            self.assertTrue(math.isclose(x, b / 6, rel_tol=1e-14))
            self.assertEqual((y, vx, vy), (0.5, b / 2, 1.))
        for omega in (-2., 2.):
            args = (0.75, -0.3, omega)
            x, y, vx, vy = mp.integrate_clockwise_rotation_2d(*args, 0.7, ax=0.2, ay=1.3)
            a, b, u, v = mp.integrate_clockwise_rotation_2d(*args, 0.3, ax=0.2, ay=1.3)
            dx, dy, du, dv = mp.integrate_clockwise_rotation_2d(u, v, omega, 0.4, ax=0.2, ay=1.3)
            for actual, expected in zip((a + dx, b + dy, du, dv), (x, y, vx, vy), strict=True):
                self.assertAlmostEqual(actual, expected, places=14)
        with self.assertRaises(ValueError):
            mp.integrate_clockwise_rotation_2d(1., 0., 1., 1., ay=math.nan)
        with self.assertRaises(ValueError):
            charged_particle_cyclotron_drift(1., bz_tesla=0.)

    def test_normalized_pair_and_scale_invariance(self):
        from ssislib.exam_science_catalog import diatomic_harmonic_vibrations
        from ssislib.two_body_spring_reference import two_body_spring_state
        from ssislib.two_body_thermal_reference import two_body_thermal_state

        self.assertEqual(mp.normalized_pair(1e200, 1e-200), (1., 0., 1e-200))
        self.assertEqual(mp.normalized_pair(1e-200, 1e200), (0., 1., 1e-200))
        self.assertEqual(mp.normalized_pair(1e308, 1e308), (0.5, 0.5, 5e307))
        for bad in (0., -1., math.inf, math.nan, True):
            with self.assertRaises(ValueError):
                mp.normalized_pair(bad, 1.)
            with self.assertRaises(ValueError):
                mp.normalized_pair(1., bad)
        for scale in (1e-200, 1., 1e200):
            state = two_body_spring_state(0.5, m1_kg=scale, m2_kg=2*scale, spring_k=18*scale)
            ref = two_body_spring_state(0.5)
            for key, value in ref.items():
                factor = scale if key == "total_energy_j" else 1.
                self.assertAlmostEqual(state[key] / factor, value, places=12)
            atom = diatomic_harmonic_vibrations(mass1_amu=scale, mass2_amu=scale)
            self.assertTrue(math.isclose(atom["reduced_mass_kg"] / scale, 0.5 * 1.66053906660e-27))
            thermal = two_body_thermal_state(1., c1_j_per_k=scale, c2_j_per_k=2*scale,
                                             conductance_w_per_k=0.15*scale)
            self.assertAlmostEqual(thermal["tau_s"], 40 / 9)
            self.assertAlmostEqual(thermal["t1_k"] + 2*thermal["t2_k"], 960., places=11)

    def test_entropy_near_equilibrium_and_isothermal_pressure(self):
        from decimal import Decimal as D, localcontext
        from ssislib.atmospheric_profile_reference import atmospheric_pressure_profile
        from ssislib.two_body_thermal_reference import two_body_thermal_state

        with localcontext() as ctx:
            ctx.prec = 90
            for u in (0.00999, -0.00999):
                expected_ramp = D(u) - (1 + D(u)).ln()
                self.assertTrue(math.isclose(mp.log1p_ramp(u), float(expected_ramp), rel_tol=1e-15))
            for initial in (300., math.nextafter(300., math.inf), 300.0000001, 299.9999999, 360., 2000.):
                a, b = D(initial), D(300)
                for t in (0., 1e-12, 1., 1e4):
                    q = (a - b) * D(200) / 3 * (1 - (-D(t) * 9 / 40).exp())
                    expected = 100 * (1 - q / (100*a)).ln() + 200 * (1 + q / (200*b)).ln()
                    actual = two_body_thermal_state(t, t1_0_k=initial)["entropy_production_j_per_k"]
                    self.assertGreaterEqual(actual, 0.)
                    self.assertTrue(math.isclose(actual, float(expected), rel_tol=1e-12),
                                    (initial, t, actual, expected))

        for z in (0., 1000.):
            for lapse in (0., 1e-320):
                state = atmospheric_pressure_profile(z, lapse_rate_k_per_m=lapse)
                expected = 101325. * math.exp(-z / state["scale_height_m"])
                self.assertTrue(math.isclose(state["pressure_pa"], expected, rel_tol=1e-14))
        with self.assertRaises(ValueError):
            atmospheric_pressure_profile(300., t0_k=300., lapse_rate_k_per_m=1.)

    def test_slow_pole_survives_strong_damping(self):
        from ssislib.rlc_circuit_reference import rlc_natural_response
        from ssislib.torsion_pendulum_reference import torsion_pendulum_state

        # At gamma=1e10, gamma - sqrt(gamma**2 - 1) rounds to zero.
        # The slow rate is 1/(2*gamma) to relative error below 1e-20.
        t = 2e10
        circuit = rlc_natural_response(t, resistance_ohm=t, capacitance_f=1., q0_c=1.)
        rod = torsion_pendulum_state(t, inertia_kg_m2=1., torsion_k_nm_per_rad=1.,
                                     damping_c=t, theta0_rad=1.)
        for state, pos, speed in ((circuit, "charge_c", "current_a"),
                                  (rod, "theta_rad", "omega_rad_s")):
            self.assertEqual(state["regime"], "overdamped")
            self.assertTrue(math.isclose(state[pos], math.exp(-1.), rel_tol=1e-14))
            self.assertTrue(math.isclose(state[speed], -math.exp(-1.) / t, rel_tol=1e-14))
            self.assertAlmostEqual(state["dissipated_energy_j"], -0.5 * math.expm1(-2.), places=14)
        x, v, _ = mp.damped_second_order_state(0., 1., 1e10, 1., t)
        self.assertTrue(math.isclose(x, math.exp(-1.) / t, rel_tol=1e-14))
        self.assertTrue(math.isclose(v, -math.exp(-1.) / t**2, rel_tol=1e-14))
        self.assertEqual(mp.damped_second_order_state(1., 1., 1e20, 1e20, 0.)[:2], (1., 1.))

    def test_signed_harmonic_basis_and_rotation(self):
        self.assertEqual(mp.harmonic_basis(0., 3.), (1., 0., 3.))
        for omega in (-2., -1e-16, 0., 1e-16, 2.):
            x, y, vx, vy = mp.integrate_clockwise_rotation_2d(1., 0., omega, 0.5)
            self.assertAlmostEqual(math.hypot(vx, vy), 1.)
            self.assertEqual((x, vx), mp.harmonic_state(0., 1., abs(omega), 0.5))
            if omega:
                expected = -2 * math.sin(omega / 4)**2 / omega
                self.assertTrue(math.isclose(y, expected, rel_tol=1e-14))
        for omega, t in ((True, 1.), (math.inf, 1.), (1., -1.), (1., math.nan)):
            with self.assertRaises(ValueError):
                mp.harmonic_basis(omega, t)

    def test_two_phase_stop_observations(self):
        from ssislib.inverted_pendulum_reference import pendulum_stop_trajectory

        for n in (2, 17, 40):
            result = pendulum_stop_trajectory(0.125, 2., g=10., half_period=0.3, steps_per_phase=n)
            self.assertEqual(len(result["t"]), 2 * n + 1)
            self.assertTrue(all(a < b for a, b in zip(result["t"], result["t"][1:])))
            self.assertEqual(result["theta"][n], -0.0625)
            self.assertEqual(result["final_theta"], 0.)
            self.assertEqual(result["final_cart_vel"], 0.)
            for i, t in enumerate(result["t"]):
                center, amp, dt, v0 = ((1/32, 3/32, t, 0.) if i <= n else
                                       (-1/32, -1/32, t - 0.3, 3/32))
                w = math.pi / 0.3
                q = amp * math.cos(w * dt)
                self.assertAlmostEqual(result["theta"][i], center + q, places=14)
                self.assertAlmostEqual(result["cart_accel"][i], 10 * (center + q) + 2 * w*w*q, places=12)
                expected = v0 + 10 * center * dt + amp * (10 / w + 2 * w) * math.sin(w * dt)
                self.assertAlmostEqual(result["cart_vel"][i], expected, places=13)

    def test_relaxation_weights_and_integrals(self):
        from decimal import Decimal, localcontext

        with localcontext() as ctx:
            ctx.prec = 85
            for u in (0., 1e-20, 1e-8, 0.00999, 0.01, 1., 50., 1000.):
                x = Decimal.from_float(u)
                decay = (-x).exp()
                rise = 1 - decay
                actual = (*mp.relaxation_weights(u), *mp.integrated_relaxation_weights(u))
                for got, expected in zip(actual, (decay, rise, rise, x - rise), strict=True):
                    self.assertTrue(math.isclose(got, float(expected), rel_tol=1e-13), (u, got, expected))
        for fn in (mp.relaxation_weights, mp.integrated_relaxation_weights):
            for bad in (-1., math.nan, math.inf, True):
                with self.assertRaises(ValueError):
                    fn(bad)
        self.assertEqual(mp.first_order_relaxation(1., 1e20, 1., 0.), 1.)
        self.assertEqual(mp.first_order_relaxation(0., 1e20, 1., 1e-20), 1.)
        self.assertEqual(mp.first_order_relaxation(1., 0., 1., 50.), math.exp(-50.))

    def test_integrated_relaxation_square(self):
        from decimal import Decimal, localcontext

        with localcontext() as ctx:
            ctx.prec = 100
            for u in (0., 1e-20, 1e-8, 0.00999, 0.01, 0.2, 1., 50., 1000.):
                x = Decimal.from_float(u)
                decay = (-x).exp()
                for start, end in ((3, 0), (0, -49), (12, -49), (2, 2)):
                    diff = start - end
                    expected = (end**2 * x + 2 * end * diff * (1 - decay)
                                + diff**2 * (1 - decay**2) / 2)
                    got = mp.integrated_relaxation_square(start, end, u)
                    self.assertTrue(math.isclose(got, float(expected), rel_tol=1e-11),
                                    (u, start, end, got, expected))

    def test_relaxation_physics_limits(self):
        from ssislib.conductor_rail_reference import conductor_rail_capacitor, conductor_rail_resistor
        from ssislib.rod_wall_reference import separation_cos
        from ssislib.viscous_projectile_reference import viscous_projectile_state

        for t in (1e-20, 1e-16):
            state = viscous_projectile_state(t, vx0_mps=0., vy0_mps=0.)
            self.assertTrue(math.isclose(state["drag_dissipated_j"], 0.2 * 9.8**2 * t**3 / 3,
                                         rel_tol=1e-14))
            moving = viscous_projectile_state(t)
            self.assertTrue(math.isclose(moving["drag_dissipated_j"], 0.2 * 244 * t, rel_tol=1e-14))
            self.assertTrue(math.isclose(state["vy_mps"], -9.8 * t, rel_tol=1e-14))
            self.assertTrue(math.isclose(state["y_m"], -4.9 * t * t, rel_tol=1e-14))
        for t in (0., 1e-16, 0.3, 10., 1e4):
            for model in (conductor_rail_resistor, conductor_rail_capacitor):
                state = model(t)
                heat = state["joule_heat_j"]
                if t == 1e-16:
                    self.assertTrue(math.isclose(heat, 0.5 * t, rel_tol=1e-14))
                residual = mp.balance_residual(2.5, state["kinetic_energy_j"],
                                               -heat, -state.get("capacitor_energy_j", 0.))
                self.assertAlmostEqual(residual, 0., delta=3e-15)
        for ratio in (0.1, 1., 10.):
            c = separation_cos(1., ratio, theta0=0.3)
            self.assertAlmostEqual((ratio - 1) * c**3 + 3 * c, 2 * math.cos(0.3), places=14)

    def test_balance_residual_signed_increments(self):
        # Stock counts, including a return, and both signs of discrepancy.
        self.assertEqual(mp.balance_residual(10, 14, 7, -4, 1), 0)
        self.assertEqual(mp.balance_residual(10, 13, 7, -4, 1), -1)
        self.assertEqual(mp.balance_residual(-2, -1), 1)
        self.assertEqual(mp.balance_residual(1e20, 1, -1e20, 1), 0)
        for bad in (True, math.nan, math.inf, -math.inf):
            for args in ((bad, 0), (0, bad), (0, 0, bad)):
                with self.assertRaises(ValueError):
                    mp.balance_residual(*args)

    def test_versine_and_cos_diff_avoid_cancellation_near_zero(self):
        theta = 1e-8
        # True versine ~ theta^2 / 2 = 5e-17 (naive 1 - cos(theta) rounds to 0.0 in float64)
        self.assertAlmostEqual(mp.versine(theta), 0.5e-16, places=28)
        res = nonlinear_pendulum_period(length_m=1.0, gravity_mps2=10.0, theta0_rad=theta, mass_kg=1.0)
        self.assertGreater(res["initial_energy_j"], 0.0)

        # cos_diff for close angles: naive cos(theta) - cos(theta + eps) loses digits
        eps = 1e-9
        t0 = 1.0 + eps
        self.assertAlmostEqual(mp.cos_diff(1.0, t0), math.sin(1.0) * (t0 - 1.0), places=16)
        self.assertGreater(impact_speed(1.0, t0, 1.0, g=9.8), 0.0)

    def test_quadratic_positive_roots_vieta_precision(self):
        b = 1e8
        c = 2.0
        small, large = mp.quadratic_positive_roots(b, c)
        self.assertAlmostEqual(small * large, c, places=15)
        self.assertAlmostEqual(small, 2e-8, places=22)

        modes = double_pendulum_small_modes(m1_kg=1e6, m2_kg=1.0, l1_m=1.0, l2_m=1.0, g_mps2=9.8)
        self.assertGreater(modes["omega_low_rad_s"], 0.0)
        self.assertGreater(modes["omega_high_rad_s"], modes["omega_low_rad_s"])

    def test_exp_diff_ratio_and_log_ratio_smooth_across_degenerate_rates(self):
        t = 2.5
        exact = t * math.exp(-0.5 * t)
        self.assertAlmostEqual(mp.exp_diff_ratio(0.5, 0.5, t), exact, places=15)
        for delta in (1e-14, 1e-10, 1e-6, -1e-10):
            val = mp.exp_diff_ratio(0.5, 0.5 + delta, t)
            self.assertAlmostEqual(val, exact * math.exp(-0.5 * min(0.0, delta) * t), places=4)
            self.assertTrue(math.isfinite(val) and val > 0.0)

        self.assertAlmostEqual(mp.log_ratio_over_diff(0.5, 0.5), 2.0, places=15)
        self.assertAlmostEqual(mp.log_ratio_over_diff(0.5, 0.5 + 1e-10), 2.0, places=8)

        # Consecutive reaction stays smooth across k1 == k2 and k1 ~ k2 (outside old 1e-12 branch)
        s_eq = consecutive_reaction_state(1.0, a0=2.0, k1=0.5, k2=0.5)
        s_near = consecutive_reaction_state(1.0, a0=2.0, k1=0.5, k2=0.5 + 1e-10)
        self.assertAlmostEqual(s_eq["b"], s_near["b"], places=8)
        self.assertAlmostEqual(s_eq["b_max"], s_near["b_max"], places=8)

    def test_damped_second_order_continuity_and_scale_invariance(self):
        from ssislib.rlc_circuit_reference import rlc_natural_response
        from ssislib.torsion_pendulum_reference import torsion_pendulum_state

        # Near-critical overdamped (damping = w0 * (1 + 1e-10)) must agree smoothly with critical
        x_crit, v_crit, reg_crit = mp.damped_second_order_state(1.0, 0.5, 10.0, 10.0, 0.3)
        x_over, v_over, reg_over = mp.damped_second_order_state(1.0, 0.5, 10.0 * (1.0 + 1e-10), 10.0, 0.3)
        self.assertEqual(reg_crit, "critically_damped")
        self.assertEqual(reg_over, "overdamped")
        self.assertAlmostEqual(x_crit, x_over, places=8)
        self.assertAlmostEqual(v_crit, v_over, places=7)

        # High-frequency MHz RLC (disc ~ 1e12, relative check avoids false under/over classification)
        rlc = rlc_natural_response(1e-6, resistance_ohm=2000.0, inductance_h=1e-3, capacitance_f=1e-9, q0_c=1e-6)
        self.assertEqual(rlc["regime"], "critically_damped")
        tor = torsion_pendulum_state(0.5)
        self.assertEqual(tor["regime"], "underdamped")

    def test_quadratic_largest_nonneg_root_and_clamp_unit(self):
        from ssislib.immune_feedback_reference import immune_cytokine_steady_state
        from ssislib.two_stage_rc_reference import two_stage_rc_poles
        from ssislib.weak_acid_equilibrium_reference import weak_acid_ph

        self.assertAlmostEqual(mp.quadratic_largest_nonneg_root(1.0, 1e8, -1.0), 1e-8, places=22)
        self.assertAlmostEqual(mp.clamp_unit(1.0 + 1e-15), 1.0)
        with self.assertRaises(ValueError):
            mp.clamp_unit(1.01)

        ph = weak_acid_ph(concentration_m=1e-10, k_a=1e-2)
        self.assertTrue(0.0 < ph["ph"] < 7.5)
        imm = immune_cytokine_steady_state(antigen_drive=1e-9, feedback_gain=0.0, k_half=1e3)
        self.assertGreater(imm["cytokine_steady"], 0.0)
        rc = two_stage_rc_poles(r1_ohm=1.0, c1_f=1e-9, r2_ohm=1e6, c2_f=1e-3)
        self.assertGreater(rc["rate_slow_per_s"], 0.0)

    def test_boundary_clamping_and_launch_flight_time(self):
        from ssislib.bragg_diffraction_reference import bragg_diffraction_angles
        from ssislib.loop_collision_reference import loop_state
        from ssislib.rod_wall_reference import separation_state
        from ssislib.spring_launch_reference import analytic_launch

        # Exact 2*d == n*wl boundary (sin_th == 1.0 or 1.0 + 1e-16) must not raise ValueError
        bragg = bragg_diffraction_angles(lattice_d_nm=0.25, wavelength_nm=0.1, max_order=5)
        self.assertAlmostEqual(bragg["angles_deg"][-1], 90.0, places=10)

        loop = loop_state(4.0, 2.0, mass_a_kg=1.0, mass_b_kg=1.0, restitution=1.0)
        self.assertFalse(loop["clears_loop"])
        rod = separation_state(m_a=1.0, m_b=1.0, length=1.0, theta0=math.pi / 4)
        self.assertGreater(rod["omega_sep"], 0.0)
        spring = analytic_launch(30.0)
        self.assertGreater(spring["flight_time_s"], 0.0)

    def test_rotation_integration_gene_expression_and_donnan(self):
        from ssislib.charged_particle_em_reference import charged_particle_cyclotron_drift
        from ssislib.coriolis_deflection_reference import coriolis_inertial_circle
        from ssislib.donnan_equilibrium_reference import donnan_equilibrium_state
        from ssislib.gene_expression_reference import gene_expression_state

        # Small-angle rotation limit: omega -> 0 and tiny omega*t must approach straight-line motion cleanly
        x0, y0, vx0, vy0 = mp.integrate_clockwise_rotation_2d(3.0, -4.0, 0.0, 2.0)
        self.assertEqual((x0, y0, vx0, vy0), (6.0, -8.0, 3.0, -4.0))

        xs, ys, _, _ = mp.integrate_clockwise_rotation_2d(10.0, 5.0, 1e-9, 1.0)
        self.assertAlmostEqual(xs, 10.0, places=7)
        self.assertAlmostEqual(ys, 5.0, places=7)

        cor = coriolis_inertial_circle(1e-3, vx0_mps=10.0, vy0_mps=2.0)
        self.assertAlmostEqual(cor["x_m"], 0.01, places=5)
        em = charged_particle_cyclotron_drift(1e-9, bz_tesla=1.0, ey_v_per_m=0.0, vx0_mps=1e6, vy0_mps=0.0)
        self.assertAlmostEqual(em["x_m"], 1e-3, places=10)

        # Gene expression: smooth across gamma_m == gamma_p and near-equal rates
        g_eq = gene_expression_state(2.0, gamma_m=0.4, gamma_p=0.4, m0=1.0, p0=2.0)
        g_near = gene_expression_state(2.0, gamma_m=0.4, gamma_p=0.4 + 1e-10, m0=1.0, p0=2.0)
        self.assertAlmostEqual(g_eq["protein"], g_near["protein"], places=8)

        # Donnan: high fixed charge zp >> c_out avoids cancellation in a_in
        don = donnan_equilibrium_state(c_out_mol_l=1e-4, z_p_conc_eq_l=1.0)
        self.assertAlmostEqual(don["a_in_mol_l"] * don["m_in_mol_l"], 1e-8, places=18)

    def test_exp1_ramp_and_small_time_conservation(self):
        from ssislib.conductor_rail_reference import conductor_rail_capacitor, conductor_rail_resistor
        from ssislib.coupled_modes_reference import coupled_modes_state
        from ssislib.two_body_thermal_reference import two_body_thermal_state
        from ssislib.viscous_projectile_reference import viscous_projectile_state

        x = 1e-8
        self.assertAlmostEqual(mp.exp1_ramp(x), x * x * (0.5 - x / 6.0), places=28)
        proj = viscous_projectile_state(1e-6, vx0_mps=0.0, vy0_mps=0.0, g_mps2=9.8)
        self.assertAlmostEqual(proj["y_m"], -0.5 * 9.8 * 1e-12, places=18)

        rail_r = conductor_rail_resistor(1e-9, v0_mps=5.0)
        self.assertGreater(rail_r["joule_heat_j"], 0.0)
        rail_c = conductor_rail_capacitor(1e-9, v0_mps=5.0)
        self.assertGreater(rail_c["joule_heat_j"], 0.0)

        therm = two_body_thermal_state(1e-9)
        self.assertGreater(therm["entropy_production_j_per_k"], 0.0)

        cm = coupled_modes_state(0.0, wall_k=16.0, coupling_k=1e-10, mass_kg=1.0)
        self.assertAlmostEqual(cm["beat_period_s"], math.pi * 8.0 / 1e-10, places=-2)

    def test_polar_spherical_rate_and_spin_precession_stability(self):
        from ssislib.damped_driven_oscillator_reference import damped_driven_oscillator_steady
        from ssislib.elastic_wall_collisions_reference import elastic_wall_collisions_count
        from ssislib.foucault_pendulum_reference import foucault_pendulum_precession
        from ssislib.geostrophic_adjustment_reference import geostrophic_equilibrium_state
        from ssislib.spin_precession_reference import spin_precession_state

        r, th = mp.to_polar(3.0, 4.0)
        self.assertAlmostEqual(r, 5.0, places=14)
        x, y = mp.from_polar(r, th)
        self.assertAlmostEqual(x, 3.0, places=14)
        self.assertAlmostEqual(y, 4.0, places=14)

        self.assertAlmostEqual(mp.spherical_normal_rate(30.0, 2.0), 1.0, places=14)
        with self.assertRaises(ValueError):
            mp.spherical_normal_rate(0.0, 1.0)
        self.assertAlmostEqual(mp.spherical_normal_rate(90.0, 2.0, include_poles=True), 2.0, places=14)

        # Large damping*t where tanh(eta) rounds to 1.0: sech(eta) keeps transverse spin non-zero
        spin = spin_precession_state(100.0, gyro_ratio=1.0, bz_tesla=2.0, damping_alpha=0.1, theta0_rad=1.0)
        self.assertGreater(math.hypot(spin["mx"], spin["my"]), 0.0)
        self.assertAlmostEqual(spin["mx"] ** 2 + spin["my"] ** 2 + spin["mz"] ** 2, 1.0, places=14)

        osc = damped_driven_oscillator_steady(4.0 + 1e-10, mass_kg=1.0, damping_newtons_times_seconds_per_meter=0.4, stiffness_newtons_per_meter=16.0)
        self.assertGreater(osc["phase_lag_rad"], 0.0)
        self.assertGreater(foucault_pendulum_precession()["precession_period_s"], 0.0)
        self.assertGreater(geostrophic_equilibrium_state()["rossby_radius_m"], 0.0)
        self.assertEqual(elastic_wall_collisions_count(big_mass_kg=100.0, small_mass_kg=1.0)["collision_count"], 31)

        from ssislib.magnetic_mirror_reference import magnetic_mirror_turning_point
        from ssislib.rutherford_scattering_reference import rutherford_scattering_angle

        # Pitch angle 90 - 1e-7 deg: 1/sin^2 - 1 cancels, whereas cot(pitch) preserves full accuracy
        mir = magnetic_mirror_turning_point(pitch_angle_deg=90.0 - 1e-7, gradient_alpha_per_m2=4.0)
        self.assertAlmostEqual(mir["z_turn_m"], 0.5 * math.radians(1e-7), places=14)
        self.assertGreater(rutherford_scattering_angle()["scattering_angle_rad"], 0.0)

    def test_epsilon_conventions(self):
        self.assertEqual(mp.MACHINE_EPS, math.ulp(1.0))
        self.assertIn("EPS_ODE_REGIME", mp.TOLERANCES)
        self.assertTrue(mp.near_zero(0.0))
        self.assertTrue(mp.near_zero(2.0 * mp.MACHINE_EPS * 1e3, 1e3))
        self.assertFalse(mp.near_zero(1e-6, 1.0))

    def test_tolerance_boundaries_and_exact_zero(self):
        for scale in (2.**-100, 1., 2.**100):
            edge = scale * mp.EPS_ODE_REGIME
            self.assertTrue(mp.near_zero(-edge, scale, rel_tol=mp.EPS_ODE_REGIME))
            self.assertFalse(mp.near_zero(math.nextafter(edge, math.inf), scale,
                                          rel_tol=mp.EPS_ODE_REGIME))
        self.assertTrue(mp.near_zero(0., rel_tol=0))
        self.assertFalse(mp.near_zero(math.ulp(0.), rel_tol=0.))
        for sign in (-1., 1.):
            edge = 1. + mp.MACHINE_EPS
            self.assertEqual(mp.clamp_unit(sign*edge, tol=mp.MACHINE_EPS), sign)
            with self.assertRaises(ValueError):
                mp.clamp_unit(sign*math.nextafter(edge, math.inf), tol=mp.MACHINE_EPS)
            with self.assertRaises(ValueError):
                mp.clamp_unit(sign*edge, tol=0.)

    def test_invalid_tolerances_cannot_silently_accept_values(self):
        for tol in (None, True, False, -1., math.nan, math.inf, -math.inf, "1"):
            with self.subTest(tol=tol, operation="clamp"), self.assertRaises(ValueError):
                mp.clamp_unit(1.5, tol=tol)
            with self.subTest(tol=tol, operation="near_zero"), self.assertRaises(ValueError):
                mp.near_zero(.5, rel_tol=tol)

    def test_harmonic_state_and_oscillators(self):
        from ssislib.coupled_modes_reference import coupled_modes_state
        from ssislib.mutual_inductance_reference import mutual_inductance_lc_state
        from ssislib.plasma_oscillation_reference import plasma_frequency_state

        x0, v0 = mp.harmonic_state(2.0, 3.0, 0.0, 4.0)
        self.assertEqual((x0, v0), (14.0, 3.0))

        xs, vs = mp.harmonic_state(1.0, 2.0, 1e-9, 1.0)
        self.assertAlmostEqual(xs, 3.0, places=10)
        self.assertAlmostEqual(vs, 2.0, places=10)

        self.assertAlmostEqual(coupled_modes_state(0.0)["x1_m"], 1.0, places=12)
        self.assertAlmostEqual(mutual_inductance_lc_state(0.0)["q1_c"], 2.0, places=12)
        self.assertAlmostEqual(plasma_frequency_state(0.0)["displacement_m"], 1e-4, places=14)

    def test_log1p_ramp_and_first_order_relaxation(self):
        from ssislib.henry_partition_reference import henry_partition_state
        from ssislib.langmuir_adsorption_reference import langmuir_adsorption_state
        from ssislib.reversible_reaction_reference import reversible_reaction_state
        from ssislib.rocket_ascent_reference import rocket_tsiolkovsky_burnout

        u = 1e-8
        self.assertAlmostEqual(mp.log1p_ramp(u), u * u * (0.5 - u / 3.0), places=28)

        # Tiny fuel fraction: altitude must stay strictly positive under g=0 (no u - ln(1+u) cancellation)
        rkt = rocket_tsiolkovsky_burnout(
            initial_mass_kg=100.0 + 1e-6,
            dry_mass_kg=100.0,
            exhaust_vel_mps=2500.0,
            burn_rate_kg_s=1.0,
            g_mps2=0.0,
        )
        self.assertGreater(rkt["burnout_altitude_m"], 0.0)
        self.assertAlmostEqual(rkt["burnout_altitude_m"], 2500.0 * 100.0 * 0.5 * (1e-8) ** 2, places=18)

        self.assertAlmostEqual(mp.first_order_relaxation(1.0, 0.25, 0.0, 5.0), 1.0, places=15)
        self.assertGreater(reversible_reaction_state(1.0)["b"], 0.0)
        self.assertGreater(langmuir_adsorption_state(1.0)["theta"], 0.0)
        self.assertGreater(henry_partition_state(1.0)["c_liq"], 0.0)

    def test_logistic_expm1_over_and_rebound_references(self) -> None:
        from ssislib.autocatalytic_reaction_reference import autocatalytic_reaction_state
        from ssislib.isostatic_rebound_reference import isostatic_rebound_state
        from ssislib.logistic_growth_reference import logistic_growth_state
        from ssislib.second_order_reaction_reference import second_order_reaction_state

        self.assertAlmostEqual(mp.expm1_over(0.0), 1.0, places=15)
        self.assertAlmostEqual(mp.expm1_over(1e-9), 1.0 + 0.5e-9, places=15)

        y_t, t_inf = mp.logistic_curve(10.0, 100.0, 0.8, 0.0)
        self.assertAlmostEqual(y_t, 10.0, places=15)
        self.assertAlmostEqual(t_inf, math.log(9.0) / 0.8, places=15)
        self.assertGreater(logistic_growth_state(1.0)["population"], 10.0)
        self.assertGreater(autocatalytic_reaction_state(1.0)["b"], 0.05)

        eq = second_order_reaction_state(2.0, a0=1.0, b0=1.0, k=0.5)
        near_eq = second_order_reaction_state(2.0, a0=1.0, b0=1.0 + 1e-10, k=0.5)
        self.assertAlmostEqual(eq["a"], 0.5, places=15)
        self.assertAlmostEqual(near_eq["a"], 0.5, places=9)

        tau = 1000.0
        rebound = isostatic_rebound_state(1e-9 * tau, ice_thickness_m=1000.0, relaxation_tau_s=tau)
        self.assertGreater(rebound["uplift_m"], 0.0)
        self.assertAlmostEqual(rebound["uplift_m"], rebound["initial_depression_m"] * 1e-9, places=14)

    def test_hill_saturation_and_hardened_references(self) -> None:
        from ssislib.competitive_inhibition_reference import competitive_inhibition_rate
        from ssislib.cytokine_receptor_reference import cytokine_receptor_steady_state
        from ssislib.eddy_brake_reference import eddy_brake_entry
        from ssislib.facilitated_transport_reference import facilitated_transport_flux
        from ssislib.hemoglobin_bohr_reference import hemoglobin_bohr_saturation
        from ssislib.hill_kinetics_reference import hill_kinetics_rate
        from ssislib.leaky_integrate_fire_reference import lif_firing_rate
        from ssislib.michaelis_menten_reference import michaelis_menten_state
        from ssislib.stokes_settling_reference import stokes_settling_state
        from ssislib.ultracentrifuge_reference import ultracentrifuge_equilibrium

        self.assertEqual(mp.hill_saturation(0.0, 2.0, 3.0), 0.0)
        self.assertAlmostEqual(mp.hill_saturation(1e200, 1e199, 4.0), 1.0 / (1.0 + 1e-4), places=15)
        self.assertGreater(hill_kinetics_rate(1.0)["rate"], 0.0)
        self.assertGreater(hemoglobin_bohr_saturation(40.0)["saturation"], 0.0)
        self.assertGreater(cytokine_receptor_steady_state()["receptor_occupancy"], 0.0)
        self.assertAlmostEqual(competitive_inhibition_rate(0.0)["activity_ratio"], 1.0 / 3.0, places=15)

        delta = 2.0**-40
        flux = facilitated_transport_flux(c_out=1.0, c_in=1.0 - delta, j_max=0.5, k_t=0.4)
        self.assertAlmostEqual(flux["net_flux"], 0.5 * 0.4 * delta / (1.4 * (1.4 - delta)), places=20)
        self.assertGreater(michaelis_menten_state(1.0)["rate"], 0.0)

        stokes = stokes_settling_state(1e-12)
        self.assertGreater(stokes["distance_m"], 0.0)
        eddy = eddy_brake_entry(v0_mps=1e6, b_tesla=1e-4)
        self.assertGreater(eddy["joule_heat_j"], 0.0)
        self.assertGreater(ultracentrifuge_equilibrium(1.0, r_ref_m=0.05 + 1e-12, r0_m=0.05)["equilibrium_conc_ratio"], 1.0)
        self.assertGreater(lif_firing_rate(i_ext_a=1.0)["firing_rate_hz"], 0.0)

    def test_bisect_root_and_kepler_atmosphere_allele(self) -> None:
        from ssislib.acid_base_titration_reference import weak_acid_titration_point
        from ssislib.allele_selection_reference import hardy_weinberg_selection_step
        from ssislib.atmospheric_profile_reference import atmospheric_pressure_profile
        from ssislib.fermat_refraction_reference import snell_refraction_point
        from ssislib.kepler_orbit_reference import kepler_orbit_elements

        self.assertAlmostEqual(mp.bisect_root(lambda x: x * x - 2.0, 0.0, 2.0), math.sqrt(2.0), places=15)
        self.assertLess(snell_refraction_point()["snell_residual"], 1e-12)
        self.assertLess(weak_acid_titration_point(12.5)["charge_residual"], 1e-12)

        dv = 2.0**-40
        orb = kepler_orbit_elements(mu_m3_s2=1.0, r0_m=1.0, v_perp0_mps=1.0 + dv)
        self.assertAlmostEqual(orb["eccentricity"], (1.0 + dv) ** 2 - 1.0, places=20)
        self.assertEqual(orb["r_periapsis_m"], 1.0)

        p_iso = atmospheric_pressure_profile(100.0, lapse_rate_k_per_m=0.0)["pressure_pa"]
        p_tiny = atmospheric_pressure_profile(100.0, lapse_rate_k_per_m=1e-12)["pressure_pa"]
        self.assertLess(abs(p_tiny - p_iso) / p_iso, 1e-12)

        sel = hardy_weinberg_selection_step(0.5, w_aa=1.0, w_ab=1.0, w_bb=1.0 - dv)
        self.assertAlmostEqual(sel["delta_p"], (0.25 * 0.5 * dv) / sel["mean_fitness"], places=20)

    def test_toggle_fhn_chemostat_spring_sir_rabi(self) -> None:
        from ssislib.chemostat_reference import chemostat_steady_state
        from ssislib.fitzhugh_nagumo_reference import fitzhugh_nagumo_nullcline_equilibrium
        from ssislib.genetic_toggle_reference import genetic_toggle_symmetric_fixed_point
        from ssislib.rabi_oscillation_reference import rabi_population_state
        from ssislib.sir_epidemic_reference import sir_epidemic_thresholds
        from ssislib.two_body_spring_reference import two_body_spring_state

        tog = genetic_toggle_symmetric_fixed_point(alpha=4.0, hill_n=2.0)
        self.assertTrue(tog["is_bistable"])
        fhn = fitzhugh_nagumo_nullcline_equilibrium()
        self.assertAlmostEqual(fhn["w_star"], (fhn["v_star"] + 0.7) / 0.8, places=15)
        chem = chemostat_steady_state()
        self.assertAlmostEqual(chem["washout_dilution_rate"], 0.8 * 2.0 / 2.4, places=15)

        e0 = two_body_spring_state(0.0)["total_energy_j"]
        e1 = two_body_spring_state(0.3)["total_energy_j"]
        self.assertAlmostEqual(e0, e1, places=12)

        sir = sir_epidemic_thresholds(population=1000.0, beta=0.4, gamma=0.1, s0=250.0 * (1.0 + 1e-6), i0=1e-12)
        self.assertAlmostEqual(sir["peak_infected"] - 1e-12, 250.0 * 0.5 * 1e-12, places=15)

        rabi = rabi_population_state(math.pi / 2.0, rabi_omega_rad_s=2.0, detuning_rad_s=1e-9)
        self.assertAlmostEqual(rabi["p_ground"], (1e-9 / 2.0) ** 2, places=24)

    def test_pendulums_shoaling_joule_heat_hawk_dove(self) -> None:
        from ssislib.cart_pendulum_reference import cart_pendulum_small_oscillation
        from ssislib.heat_diffusion_1d_reference import heat_diffusion_1d_mode
        from ssislib.inverted_pendulum_reference import stop_tilt_ratio
        from ssislib.joule_radiative_reference import joule_radiative_steady
        from ssislib.replicator_hawk_dove_reference import hawk_dove_equilibrium
        from ssislib.shallow_water_shoaling_reference import shallow_water_wave_speed

        self.assertGreater(heat_diffusion_1d_mode(1.0)["peak_temperature_k"], 0.0)
        self.assertAlmostEqual(stop_tilt_ratio(1e200, 1e200), 0.5, places=15)
        self.assertAlmostEqual(
            cart_pendulum_small_oscillation(cart_mass_kg=1e200, bob_mass_kg=1e200, length_m=0.8)["effective_length_m"],
            0.4,
            places=15,
        )
        sw = shallow_water_wave_speed(depth_m=1e200, gravity_mps2=1e200)
        self.assertAlmostEqual(sw["deep_speed_mps"], 1e200, places=0)
        self.assertTrue(math.isfinite(joule_radiative_steady(t_ambient_k=1e80)["steady_temp_k"]))

        delta = 2.0**-40
        hd = hawk_dove_equilibrium(resource_value_v=1.0 - delta, fighting_cost_c=1.0)
        self.assertAlmostEqual(hd["ess_dove_freq"], delta, places=20)


if __name__ == "__main__":
    unittest.main()
