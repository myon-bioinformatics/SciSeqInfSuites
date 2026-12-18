"""Tests for ssislib.rigid_body_6dof_reference."""

import math
import unittest

from ssislib.rigid_body_6dof_reference import (
    body_angular_rates_rad_s,
    body_linear_rates_mps,
    body_rates_from_zyx_euler_rates,
    body_twist_map,
    euler_rigid_body_omega_dot_rhs,
    euler_rigid_body_residual,
    rigid_body_kinetic_energy_j,
    six_dof_sinusoidal_twist_samples,
    zyx_euler_rates_from_body_rates,
)


class RigidBody6DofReferenceTests(unittest.TestCase):
    def test_body_twist_naming_units_map(self) -> None:
        linear = body_linear_rates_mps(1.0, -2.0, 3.0)
        self.assertEqual(linear["surge_u_mps"], 1.0)
        self.assertEqual(linear["sway_v_mps"], -2.0)
        self.assertEqual(linear["heave_w_mps"], 3.0)
        self.assertAlmostEqual(linear["speed_mps"], math.sqrt(14.0), places=15)

        angular = body_angular_rates_rad_s(0.1, 0.2, 0.3)
        self.assertEqual(angular["roll_p_rad_s"], 0.1)
        self.assertEqual(angular["pitch_q_rad_s"], 0.2)
        self.assertEqual(angular["yaw_r_rad_s"], 0.3)
        self.assertAlmostEqual(angular["spin_rate_rad_s"], math.sqrt(0.14), places=15)

        twist = body_twist_map(1.0, 0.0, 0.0, 0.0, 0.0, 0.5)
        self.assertEqual(twist["u_mps"], 1.0)
        self.assertEqual(twist["r_rad_s"], 0.5)

    def test_kinetic_energy_principal_axes(self) -> None:
        row = rigid_body_kinetic_energy_j(
            2.0,
            0.0,
            0.0,
            0.0,
            3.0,
            0.0,
            mass_kg=4.0,
            ix_kg_m2=1.0,
            iy_kg_m2=2.0,
            iz_kg_m2=5.0,
        )
        self.assertAlmostEqual(row["translational_ke_j"], 0.5 * 4.0 * 4.0, places=15)
        self.assertAlmostEqual(row["rotational_ke_j"], 0.5 * 2.0 * 9.0, places=15)
        self.assertAlmostEqual(
            row["kinetic_energy_j"],
            row["translational_ke_j"] + row["rotational_ke_j"],
            places=15,
        )

    def test_euler_equations_residual_vanishes_on_rhs(self) -> None:
        p, q, r = 1.0, -0.5, 0.25
        ix, iy, iz = 2.0, 3.0, 4.0
        tx, ty, tz = 0.1, -0.2, 0.3
        rhs = euler_rigid_body_omega_dot_rhs(
            p, q, r, tx, ty, tz, ix_kg_m2=ix, iy_kg_m2=iy, iz_kg_m2=iz
        )
        residual = euler_rigid_body_residual(
            p,
            q,
            r,
            rhs["p_dot_rad_s2"],
            rhs["q_dot_rad_s2"],
            rhs["r_dot_rad_s2"],
            tx,
            ty,
            tz,
            ix_kg_m2=ix,
            iy_kg_m2=iy,
            iz_kg_m2=iz,
        )
        self.assertAlmostEqual(residual["residual_norm_nm"], 0.0, places=12)
        self.assertAlmostEqual(rhs["residual_norm_nm"], 0.0, places=12)

        # Torque-free tennis-racket / intermediate-axis check on the known RHS.
        self.assertAlmostEqual(
            rhs["p_dot_rad_s2"],
            (tx - (iz - iy) * q * r) / ix,
            places=15,
        )
        self.assertAlmostEqual(
            rhs["q_dot_rad_s2"],
            (ty - (ix - iz) * r * p) / iy,
            places=15,
        )
        self.assertAlmostEqual(
            rhs["r_dot_rad_s2"],
            (tz - (iy - ix) * p * q) / iz,
            places=15,
        )

    def test_zyx_body_euler_rate_round_trip(self) -> None:
        phi, theta = 0.3, -0.4
        phi_dot, theta_dot, psi_dot = 0.1, -0.2, 0.5
        body = body_rates_from_zyx_euler_rates(
            phi_dot, theta_dot, psi_dot, phi_rad=phi, theta_rad=theta
        )
        euler = zyx_euler_rates_from_body_rates(
            body["p_rad_s"],
            body["q_rad_s"],
            body["r_rad_s"],
            phi_rad=phi,
            theta_rad=theta,
        )
        self.assertAlmostEqual(euler["phi_dot_rad_s"], phi_dot, places=12)
        self.assertAlmostEqual(euler["theta_dot_rad_s"], theta_dot, places=12)
        self.assertAlmostEqual(euler["psi_dot_rad_s"], psi_dot, places=12)

    def test_gimbal_lock_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            zyx_euler_rates_from_body_rates(
                0.0, 0.0, 1.0, phi_rad=0.0, theta_rad=math.pi / 2.0
            )
        self.assertIn("gimbal lock", str(ctx.exception).lower())

        with self.assertRaises(ValueError):
            zyx_euler_rates_from_body_rates(
                0.0, 0.0, 1.0, phi_rad=0.1, theta_rad=-math.pi / 2.0
            )

    def test_sinusoidal_twist_still_samples(self) -> None:
        rows = six_dof_sinusoidal_twist_samples(
            times_s=(0.0, 0.25, 0.5),
            omega_rad_s=2.0 * math.pi,
            u_amp_mps=1.0,
            v_amp_mps=0.0,
            w_amp_mps=0.0,
            p_amp_rad_s=0.0,
            q_amp_rad_s=0.0,
            r_amp_rad_s=0.0,
        )
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows[0]["x_m"], 0.0, places=12)
        self.assertAlmostEqual(rows[0]["u_mps"], 0.0, places=12)
        # ∫_0^{0.25} sin(2π t) dt = (1−cos(π/2))/(2π) = 1/(2π)
        self.assertAlmostEqual(rows[1]["x_m"], 1.0 / (2.0 * math.pi), places=12)
        self.assertAlmostEqual(rows[1]["u_mps"], 1.0, places=12)
        self.assertAlmostEqual(rows[1]["kinetic_energy_j"], 0.5 * 1.0 * 1.0, places=12)
        for row in rows:
            self.assertIn("surge_u_mps", row)
            self.assertIn("phi_dot_rad_s", row)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rigid_body_kinetic_energy_j(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, mass_kg=0.0)
        with self.assertRaises(ValueError):
            rigid_body_kinetic_energy_j(math.inf, 0.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            euler_rigid_body_omega_dot_rhs(0.0, 0.0, 0.0, ix_kg_m2=-1.0)
        with self.assertRaises(ValueError):
            six_dof_sinusoidal_twist_samples(times_s=())
        with self.assertRaises(ValueError):
            six_dof_sinusoidal_twist_samples(times_s=(-0.1,))


if __name__ == "__main__":
    unittest.main()
