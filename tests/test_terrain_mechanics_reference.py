"""Independent checks of ordinary terrain, passive restraint and energy."""
import math
import unittest

from ssislib.terrain_mechanics_reference import (
    mechanical_energy_balance,
    terrain_acceleration,
    unilateral_elastic_response,
)


class TerrainMechanicsReferenceTests(unittest.TestCase):
    def test_tangent_projection_flat_and_inclined(self):
        for slope in (-2.0, -1.0, 0.0, 0.5, 1.0, 2.0):
            with self.subTest(slope=slope):
                result = terrain_acceleration(slope, 0.0, gravity_meters_per_second_squared=10.0)
                tx, ty, tz = result["tangent_meters_per_second_squared"]
                self.assertAlmostEqual(tx, -10 * slope / (1 + slope * slope))
                self.assertAlmostEqual(ty, 0.0)
                self.assertAlmostEqual(tz, slope * tx)
                self.assertAlmostEqual(math.hypot(tx, tz), 10 * abs(math.sin(math.atan(slope))))
                self.assertAlmostEqual(result["normal_meters_per_second_squared"],
                                       -10 / math.sqrt(1 + slope * slope))

    def test_moving_support_and_two_dimensional_gradient(self):
        for gx, gy in ((0, 0), (1, 2), (-3, 0.5)):
            for accel in ((0, 0, 0), (2, -4, 3), (0, 0, -10)):
                with self.subTest(gradient=(gx, gy), acceleration=accel):
                    result = terrain_acceleration(gx, gy, support_acceleration_meters_per_second_squared=accel,
                                                  gravity_meters_per_second_squared=10)
                    normal = result["unit_normal"]
                    tangent = result["tangent_meters_per_second_squared"]
                    normal_accel = result["normal_meters_per_second_squared"]
                    self.assertAlmostEqual(math.hypot(*normal), 1.0)
                    self.assertAlmostEqual(sum(t*n for t, n in zip(tangent, normal)), 0.0)
                    for a, t, n in zip((-accel[0], -accel[1], -10-accel[2]), tangent, normal):
                        self.assertAlmostEqual(t + normal_accel*n, a)

    def test_restraint_force_derivative_and_dissipation(self):
        for x in (-0.4, 0.0, 0.1, 0.4):
            for v in (-4.0, -0.2, 0.0, 0.3, 4.0):
                with self.subTest(x=x, v=v):
                    result = unilateral_elastic_response(x, v, stiffness_newtons_per_meter=20,
                                                         damping_newtons_times_seconds_per_meter=3)
                    force = result["restoring_force_newtons"]
                    energy = result["elastic_energy_joules"]
                    loss = result["dissipated_power_watts"]
                    self.assertLessEqual(force, 0)
                    self.assertGreaterEqual(loss, 0)
                    self.assertAlmostEqual(energy, 10 * max(x, 0)**2)
                    self.assertAlmostEqual(force*v + 20*max(x, 0)*v, -loss)
                    if x <= 0:
                        self.assertEqual((force, energy, loss), (0, 0, 0))
                    elif v == 0:
                        h = 1e-6
                        energies = [unilateral_elastic_response(x+s*h, 0,
                                    stiffness_newtons_per_meter=20)["elastic_energy_joules"] for s in (-1, 1)]
                        self.assertAlmostEqual(force, -(energies[1]-energies[0])/(2*h), places=8)
        self.assertEqual(unilateral_elastic_response(0.1, -4, stiffness_newtons_per_meter=20,
                         damping_newtons_times_seconds_per_meter=3)["restoring_force_newtons"], 0)

    def test_explicit_damping_unit_keyword(self):
        result = unilateral_elastic_response(extension_meters=0.1,
            extension_velocity_meters_per_second=0.2, stiffness_newtons_per_meter=20,
            damping_newtons_times_seconds_per_meter=3)
        self.assertAlmostEqual(result["restoring_force_newtons"], -2.6)
        self.assertAlmostEqual(result["elastic_energy_joules"], 0.1)
        self.assertAlmostEqual(result["dissipated_power_watts"], 0.12)
        with self.assertRaises(TypeError):
            unilateral_elastic_response(0.1, 0.2, stiffness_newtons_per_meter=20,
                damping_newton_seconds_per_meter=3)

    def test_energy_balance_matches_analytic_examples(self):
        for loss in (0, 4, 10):
            # Drop 1 m at g=10 with mass=2: 20 J potential converts to kinetic and loss.
            result = mechanical_energy_balance(mass_kilograms=2, initial_speed_meters_per_second=0,
                final_speed_meters_per_second=math.sqrt(20-loss), initial_height_meters=1,
                final_height_meters=0, dissipated_energy_joules=loss, gravity_meters_per_second_squared=10)
            self.assertAlmostEqual(result["initial_mechanical_energy_joules"], 20)
            self.assertAlmostEqual(result["residual_joules"], 0)
        # 4 J external work adds 3 J kinetic and 1 J elastic energy.
        result = mechanical_energy_balance(mass_kilograms=2, initial_speed_meters_per_second=0,
            final_speed_meters_per_second=math.sqrt(3), initial_height_meters=0, final_height_meters=0,
            final_elastic_energy_joules=1, external_work_joules=4)
        self.assertAlmostEqual(result["residual_joules"], 0)
        # Deliberate omitted work must remain observable, not inferred away.
        result = mechanical_energy_balance(mass_kilograms=2, initial_speed_meters_per_second=0,
            final_speed_meters_per_second=2, initial_height_meters=0, final_height_meters=0)
        self.assertEqual(result["residual_joules"], 4)

    def test_fixed_ffss_rk4_on_passive_ramp(self):
        from ssislib.calculus import solve_ode_rk4

        gravity = 10.0
        slope_accel = math.hypot(*terrain_acceleration(-1, 0,
            gravity_meters_per_second_squared=gravity)["tangent_meters_per_second_squared"])
        initial_x, initial_v = 0.05, 0.2

        def response(x, v):
            return unilateral_elastic_response(x, v, stiffness_newtons_per_meter=20,
                                               damping_newtons_times_seconds_per_meter=2)

        def rhs(_t, state):
            x, v, _loss = state
            force = response(x, v)
            return v, slope_accel + force["restoring_force_newtons"], force["dissipated_power_watts"]

        # The test stays taut and unclipped. Independently solve the shifted
        # oscillator x'' + 2 x' + 20 x = g / sqrt(2).
        equilibrium = gravity / (20 * math.sqrt(2))
        omega = math.sqrt(19)
        a = initial_x - equilibrium
        b = (initial_v + a) / omega

        def exact(t):
            shape = a * math.cos(omega*t) + b * math.sin(omega*t)
            rate = omega * (-a * math.sin(omega*t) + b * math.cos(omega*t))
            return equilibrium + math.exp(-t)*shape, math.exp(-t)*(rate-shape)

        errors = []
        for steps in (100, 200, 400):
            result = solve_ode_rk4(rhs, 0, [initial_x, initial_v, 0], 1, steps=steps)
            error, previous_loss = 0.0, 0.0
            for t, (x, v, loss) in zip(result["t"], result["y"]):
                expected_x, expected_v = exact(t)
                error = max(error, abs(x-expected_x), abs(v-expected_v))
                self.assertGreater(x, 0)
                self.assertGreater(20*x+2*v, 0)
                self.assertGreaterEqual(loss, previous_loss)
                previous_loss = loss
                balance = mechanical_energy_balance(mass_kilograms=1,
                    initial_speed_meters_per_second=initial_v, final_speed_meters_per_second=v,
                    initial_height_meters=-initial_x/math.sqrt(2), final_height_meters=-x/math.sqrt(2),
                    initial_elastic_energy_joules=response(initial_x, initial_v)["elastic_energy_joules"],
                    final_elastic_energy_joules=response(x, v)["elastic_energy_joules"],
                    dissipated_energy_joules=loss, gravity_meters_per_second_squared=gravity)
                self.assertLess(abs(balance["residual_joules"]), 1e-6)
            errors.append(error)
        self.assertLess(errors[0], 1e-6)
        self.assertLess(errors[1], errors[0]/10)
        self.assertLess(errors[2], errors[1]/10)

    def test_invalid_and_nonfinite_inputs(self):
        for action in (
            lambda: terrain_acceleration(float("nan"), 0),
            lambda: terrain_acceleration(0, 0, support_acceleration_meters_per_second_squared=(1, 2)),
            lambda: terrain_acceleration(0, 0, gravity_meters_per_second_squared=-1),
            lambda: unilateral_elastic_response(-1, 0, stiffness_newtons_per_meter=0),
            lambda: unilateral_elastic_response(1, 0, stiffness_newtons_per_meter=1, damping_newtons_times_seconds_per_meter=-1),
            lambda: unilateral_elastic_response(1e308, 0, stiffness_newtons_per_meter=1e308),
            lambda: mechanical_energy_balance(mass_kilograms=1, initial_speed_meters_per_second=0,
                final_speed_meters_per_second=0, initial_height_meters=0, final_height_meters=0,
                dissipated_energy_joules=-1),
        ):
            with self.assertRaises(ValueError):
                action()


if __name__ == "__main__":
    unittest.main()
