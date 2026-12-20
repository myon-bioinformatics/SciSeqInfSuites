"""Scientific acceptance of tennis-racket / intermediate-axis closed forms."""

import math
import unittest

from ssislib.rigid_body_6dof_reference import (
    euler_rigid_body_omega_dot_rhs,
    euler_rigid_body_residual,
    rigid_body_kinetic_energy_j,
)
from ssislib.tennis_racket_reference import (
    VIDEO_FLIP_INTERVAL_S,
    VIDEO_I1_KG_M2,
    VIDEO_I2_KG_M2,
    VIDEO_I3_KG_M2,
    VIDEO_LAMBDA_ROUNDED_S_INV,
    VIDEO_OMEGA_RAD_S,
    VIDEO_SPIN_TURNS_PER_S,
    intermediate_axis_growth_rate,
    principal_axis_spin_stability,
    tennis_racket_euler_omega_dot,
    torque_free_angular_momentum,
    torque_free_rotational_energy_j,
    video_axes_to_body_rates,
)


def _printed_euler_omega_dot(i1, i2, i3, w1, w2, w3):
    """On-screen Euler equations, torque-free."""
    return (
        ((i2 - i3) * w2 * w3) / i1,
        ((i3 - i1) * w3 * w1) / i2,
        ((i1 - i2) * w1 * w2) / i3,
    )


class TennisRacketReferenceTests(unittest.TestCase):
    def test_video_axis_map_onto_pqr_ixiyiz(self):
        mapped = video_axes_to_body_rates(0.2, VIDEO_OMEGA_RAD_S, -0.1)
        self.assertEqual(mapped["p_rad_s"], 0.2)
        self.assertEqual(mapped["q_rad_s"], VIDEO_OMEGA_RAD_S)
        self.assertEqual(mapped["r_rad_s"], -0.1)
        self.assertEqual(mapped["ix_kg_m2"], VIDEO_I1_KG_M2)
        self.assertEqual(mapped["iy_kg_m2"], VIDEO_I2_KG_M2)
        self.assertEqual(mapped["iz_kg_m2"], VIDEO_I3_KG_M2)

    def test_video_lambda_exact_and_rounded_claim(self):
        self.assertEqual(VIDEO_I1_KG_M2, 0.42)
        self.assertEqual(VIDEO_I2_KG_M2, 0.75)
        self.assertEqual(VIDEO_I3_KG_M2, 1.15)
        self.assertEqual(VIDEO_SPIN_TURNS_PER_S, 2.0)
        self.assertAlmostEqual(VIDEO_OMEGA_RAD_S, 4.0 * math.pi, places=15)

        lam = intermediate_axis_growth_rate()
        expected = abs(VIDEO_OMEGA_RAD_S) * math.sqrt(
            (VIDEO_I2_KG_M2 - VIDEO_I1_KG_M2)
            * (VIDEO_I3_KG_M2 - VIDEO_I2_KG_M2)
            / (VIDEO_I1_KG_M2 * VIDEO_I3_KG_M2)
        )
        self.assertAlmostEqual(lam, expected, places=15)
        self.assertAlmostEqual(lam, 6.569, places=3)
        # Post rounds the computed ~6.569 s⁻¹ to 6.5.
        self.assertEqual(VIDEO_LAMBDA_ROUNDED_S_INV, 6.5)
        self.assertLess(abs(lam - VIDEO_LAMBDA_ROUNDED_S_INV), 0.07)
        self.assertEqual(VIDEO_FLIP_INTERVAL_S, 1.7)

        # Sign of Ω does not change λ = |ω| √(...).
        self.assertAlmostEqual(
            intermediate_axis_growth_rate(omega_rad_s=-VIDEO_OMEGA_RAD_S),
            lam,
            places=15,
        )

    def test_stable_min_and_max_axes_have_nonpositive_growth_squared(self):
        axis2 = principal_axis_spin_stability(spin_axis=2)
        self.assertGreater(axis2["growth_rate_squared_s_inv2"], 0.0)
        self.assertAlmostEqual(
            axis2["growth_rate_s_inv"],
            intermediate_axis_growth_rate(),
            places=15,
        )
        self.assertEqual(axis2["unstable"], 1.0)
        self.assertEqual(axis2["stable"], 0.0)

        omega = VIDEO_OMEGA_RAD_S
        eps = 1.0e-6
        i1, i2, i3 = VIDEO_I1_KG_M2, VIDEO_I2_KG_M2, VIDEO_I3_KG_M2

        # Finite-difference the existing Euler RHS at a small principal-axis wobble.
        rhs_axis1 = euler_rigid_body_omega_dot_rhs(
            omega, eps, 0.0, ix_kg_m2=i1, iy_kg_m2=i2, iz_kg_m2=i3
        )
        sigma_sq_axis1 = ((i3 - i1) / i2) * omega * rhs_axis1["r_dot_rad_s2"] / eps
        rhs_axis3 = euler_rigid_body_omega_dot_rhs(
            eps, 0.0, omega, ix_kg_m2=i1, iy_kg_m2=i2, iz_kg_m2=i3
        )
        sigma_sq_axis3 = ((i2 - i3) / i1) * omega * rhs_axis3["q_dot_rad_s2"] / eps

        axis1 = principal_axis_spin_stability(spin_axis=1)
        axis3 = principal_axis_spin_stability(spin_axis=3)
        self.assertAlmostEqual(
            axis1["growth_rate_squared_s_inv2"], sigma_sq_axis1, places=6
        )
        self.assertAlmostEqual(
            axis3["growth_rate_squared_s_inv2"], sigma_sq_axis3, places=6
        )

        for axis in (1, 3):
            row = principal_axis_spin_stability(spin_axis=axis)
            self.assertLess(row["growth_rate_squared_s_inv2"], 0.0)
            self.assertEqual(row["growth_rate_s_inv"], 0.0)
            self.assertEqual(row["lambda_s_inv"], 0.0)
            self.assertEqual(row["unstable"], 0.0)
            self.assertEqual(row["stable"], 1.0)

        # Zero spin: growth rate squared is zero on every axis.
        rest = principal_axis_spin_stability(omega_rad_s=0.0, spin_axis=2)
        self.assertEqual(rest["growth_rate_squared_s_inv2"], 0.0)
        self.assertEqual(rest["growth_rate_s_inv"], 0.0)

    def test_euler_rhs_matches_printed_equations(self):
        i1, i2, i3 = VIDEO_I1_KG_M2, VIDEO_I2_KG_M2, VIDEO_I3_KG_M2
        w1, w2, w3 = 0.35, -1.2, 0.8
        printed = _printed_euler_omega_dot(i1, i2, i3, w1, w2, w3)

        # Existing (p,q,r)/(Ix,Iy,Iz) RHS after the documented axis map.
        rhs = euler_rigid_body_omega_dot_rhs(
            w1, w2, w3, ix_kg_m2=i1, iy_kg_m2=i2, iz_kg_m2=i3
        )
        self.assertAlmostEqual(rhs["p_dot_rad_s2"], printed[0], places=15)
        self.assertAlmostEqual(rhs["q_dot_rad_s2"], printed[1], places=15)
        self.assertAlmostEqual(rhs["r_dot_rad_s2"], printed[2], places=15)

        residual = euler_rigid_body_residual(
            w1,
            w2,
            w3,
            printed[0],
            printed[1],
            printed[2],
            0.0,
            0.0,
            0.0,
            ix_kg_m2=i1,
            iy_kg_m2=i2,
            iz_kg_m2=i3,
        )
        self.assertAlmostEqual(residual["residual_norm_nm"], 0.0, places=12)

        mapped = tennis_racket_euler_omega_dot(w1, w2, w3)
        self.assertAlmostEqual(mapped["omega1_dot_rad_s2"], printed[0], places=15)
        self.assertAlmostEqual(mapped["omega2_dot_rad_s2"], printed[1], places=15)
        self.assertAlmostEqual(mapped["omega3_dot_rad_s2"], printed[2], places=15)
        self.assertAlmostEqual(mapped["residual_norm_nm"], 0.0, places=12)

        # Printed form I1 ω̇1 = (I2 − I3) ω2 ω3, and cyclic partners.
        self.assertAlmostEqual(
            i1 * mapped["omega1_dot_rad_s2"],
            (i2 - i3) * w2 * w3,
            places=15,
        )
        self.assertAlmostEqual(
            i2 * mapped["omega2_dot_rad_s2"],
            (i3 - i1) * w3 * w1,
            places=15,
        )
        self.assertAlmostEqual(
            i3 * mapped["omega3_dot_rad_s2"],
            (i1 - i2) * w1 * w2,
            places=15,
        )

    def test_torque_free_l_squared_and_rotational_energy(self):
        w1, w2, w3 = 0.4, VIDEO_OMEGA_RAD_S, -0.25
        ang = torque_free_angular_momentum(w1, w2, w3)
        expected_l_sq = (
            (VIDEO_I1_KG_M2 * w1) ** 2
            + (VIDEO_I2_KG_M2 * w2) ** 2
            + (VIDEO_I3_KG_M2 * w3) ** 2
        )
        self.assertAlmostEqual(ang["l_squared_kg2_m4_s2"], expected_l_sq, places=15)
        self.assertAlmostEqual(
            ang["l_magnitude_kg_m2_s"], math.sqrt(expected_l_sq), places=15
        )

        energy = torque_free_rotational_energy_j(w1, w2, w3, mass_kg=2.5)
        reused = rigid_body_kinetic_energy_j(
            0.0,
            0.0,
            0.0,
            w1,
            w2,
            w3,
            mass_kg=2.5,
            ix_kg_m2=VIDEO_I1_KG_M2,
            iy_kg_m2=VIDEO_I2_KG_M2,
            iz_kg_m2=VIDEO_I3_KG_M2,
        )
        self.assertEqual(energy["translational_ke_j"], 0.0)
        self.assertAlmostEqual(
            energy["rotational_ke_j"], reused["rotational_ke_j"], places=15
        )
        self.assertAlmostEqual(
            energy["rotational_ke_j"],
            0.5
            * (
                VIDEO_I1_KG_M2 * w1 * w1
                + VIDEO_I2_KG_M2 * w2 * w2
                + VIDEO_I3_KG_M2 * w3 * w3
            ),
            places=15,
        )
        self.assertAlmostEqual(
            energy["kinetic_energy_j"], energy["rotational_ke_j"], places=15
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            intermediate_axis_growth_rate(0.0, 0.75, 1.15)
        with self.assertRaises(ValueError):
            intermediate_axis_growth_rate(0.42, -0.75, 1.15)
        with self.assertRaises(ValueError):
            intermediate_axis_growth_rate(0.75, 0.42, 1.15)
        with self.assertRaises(ValueError):
            intermediate_axis_growth_rate(0.42, 0.42, 1.15)
        with self.assertRaises(ValueError):
            intermediate_axis_growth_rate(0.42, 1.15, 0.75)
        with self.assertRaises(ValueError):
            intermediate_axis_growth_rate(math.inf, 0.75, 1.15)
        with self.assertRaises(ValueError):
            principal_axis_spin_stability(spin_axis=4)
        with self.assertRaises(ValueError):
            principal_axis_spin_stability(spin_axis=True)
        with self.assertRaises(ValueError):
            torque_free_rotational_energy_j(0.0, 1.0, 0.0, mass_kg=0.0)
        with self.assertRaises(ValueError):
            video_axes_to_body_rates(math.nan, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
