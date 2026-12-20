"""Scientific acceptance of thermal-expansion closed forms."""

import unittest

from ssislib.thermal_expansion_reference import linear_expansion, volume_expansion


class ThermalExpansionReferenceTests(unittest.TestCase):
    def test_linear_and_isotropic_volume_hand_identity(self):
        delta_l = linear_expansion(1.2e-5, 2.0, 50.0)
        self.assertAlmostEqual(delta_l, 1.2e-5 * 2.0 * 50.0, places=15)
        delta_v = volume_expansion(0.008, 50.0, linear_coefficient_per_k=1.2e-5)
        self.assertAlmostEqual(delta_v, 3.0 * 1.2e-5 * 0.008 * 50.0, places=18)

    def test_heating_expands_and_cooling_contracts_for_positive_alpha(self):
        self.assertGreater(linear_expansion(2.0e-5, 1.0, 10.0), 0.0)
        self.assertLess(linear_expansion(2.0e-5, 1.0, -10.0), 0.0)
        self.assertGreater(volume_expansion(1.0, 10.0, volume_coefficient_per_k=6.0e-5), 0.0)
        self.assertLess(volume_expansion(1.0, -10.0, volume_coefficient_per_k=6.0e-5), 0.0)

    def test_isotropic_beta_equals_three_alpha_and_caller_beta_overrides(self):
        alpha, volume, delta_t = 1.0e-5, 2.0, 20.0
        isotropic = volume_expansion(volume, delta_t, linear_coefficient_per_k=alpha)
        explicit = volume_expansion(volume, delta_t, volume_coefficient_per_k=3.0 * alpha)
        self.assertAlmostEqual(isotropic, explicit, places=18)
        cube_edge = 1.0
        cube_volume = cube_edge ** 3
        cube_delta_v = volume_expansion(cube_volume, delta_t, linear_coefficient_per_k=alpha)
        linear = linear_expansion(alpha, cube_edge, delta_t)
        first_order_volume = 3.0 * (cube_edge ** 2) * linear
        self.assertAlmostEqual(cube_delta_v, first_order_volume, places=12)
        supplied = volume_expansion(
            volume,
            delta_t,
            linear_coefficient_per_k=alpha,
            volume_coefficient_per_k=4.0e-5,
        )
        self.assertAlmostEqual(supplied, 4.0e-5 * volume * delta_t, places=18)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            linear_expansion(1.0e-5, 0.0, 10.0)
        with self.assertRaises(ValueError):
            linear_expansion(-1.0, 1.0, 2.0)
        with self.assertRaises(ValueError):
            volume_expansion(1.0, 10.0)
        with self.assertRaises(ValueError):
            volume_expansion(-1.0, 10.0, linear_coefficient_per_k=1.0e-5)
        with self.assertRaises(ValueError):
            linear_expansion(True, 1.0, 10.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            volume_expansion(1.0, float("nan"), volume_coefficient_per_k=1.0e-5)


if __name__ == "__main__":
    unittest.main()
