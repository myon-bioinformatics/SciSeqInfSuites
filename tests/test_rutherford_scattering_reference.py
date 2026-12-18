"""Tests for ssislib.rutherford_scattering_reference."""

import math
import unittest

from ssislib.rutherford_scattering_reference import (
    differential_cross_section,
    forward_dominance,
    relative_yield,
    rutherford_scattering_angle,
    scattering_angle_from_impact_parameter,
)


class RutherfordScatteringReferenceTests(unittest.TestCase):
    def test_legacy_angle_unchanged(self) -> None:
        res = rutherford_scattering_angle(
            k_c=1.0, mass_kg=1.0, v_inf_mps=2.0, impact_param_m=0.5
        )
        self.assertAlmostEqual(
            res["scattering_angle_rad"], 2.0 * math.atan2(0.25, 0.5), places=12
        )

    def test_angle_from_impact_parameter_matches_foil_equation(self) -> None:
        b = 0.5
        ke = 2.0
        k, qa, qn = 1.0, 2.0, 79.0
        row = scattering_angle_from_impact_parameter(
            b, kinetic_energy_j=ke, k=k, q_alpha=qa, q_au=qn
        )
        expected = 2.0 * math.atan((k * qa * qn) / (2.0 * b * ke))
        self.assertAlmostEqual(row["scattering_angle_rad"], expected, places=12)
        self.assertAlmostEqual(row["tan_half_angle"], math.tan(0.5 * expected), places=12)

    def test_differential_cross_section_sin4_law(self) -> None:
        theta = math.radians(40.0)
        row = differential_cross_section(theta, kinetic_energy_j=1.0, k=1.0, q_alpha=1.0, q_au=1.0)
        d = 1.0  # strength/KE
        expected = (0.25 * d / math.sin(0.5 * theta) ** 2) ** 2
        self.assertAlmostEqual(row["differential_cross_section_m2_per_sr"], expected, places=12)

    def test_relative_yield_ratio(self) -> None:
        th = math.radians(30.0)
        th_ref = math.radians(60.0)
        row = relative_yield(th, reference_theta_rad=th_ref)
        expected = (math.sin(0.5 * th_ref) / math.sin(0.5 * th)) ** 4
        self.assertAlmostEqual(row["relative_yield"], expected, places=12)
        self.assertGreater(row["relative_yield"], 1.0)

    def test_forward_dominance_acceptance(self) -> None:
        row = forward_dominance()
        self.assertGreater(row["forward_over_backward_yield"], 1.0)
        self.assertEqual(row["mostly_forward"], 1.0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scattering_angle_from_impact_parameter(0.0)
        with self.assertRaises(ValueError):
            differential_cross_section(0.0)
        with self.assertRaises(ValueError):
            differential_cross_section(math.pi)
        with self.assertRaises(ValueError):
            relative_yield(math.nan)
        with self.assertRaises(ValueError):
            scattering_angle_from_impact_parameter(1.0, q_alpha=-1.0, q_au=1.0)


if __name__ == "__main__":
    unittest.main()
