"""Scientific acceptance of Archimedes buoyancy closed forms."""

import unittest

from ssislib.archimedes_buoyancy_reference import (
    STANDARD_GRAVITY_MPS2,
    apparent_weight,
    buoyant_force,
    floating_equilibrium,
)


class ArchimedesBuoyancyReferenceTests(unittest.TestCase):
    def test_buoyant_force_hand_identity(self):
        force = buoyant_force(1000.0, 0.002, g_mps2=10.0)
        self.assertAlmostEqual(force, 20.0, places=15)
        default_force = buoyant_force(1000.0, 0.002)
        self.assertAlmostEqual(default_force, 1000.0 * 0.002 * STANDARD_GRAVITY_MPS2, places=12)

    def test_apparent_weight_sign_convention(self):
        # 1 kg object, 0.0004 m³ displaced in water: buoyancy 3.92266 N at g=9.80665.
        weight = apparent_weight(1.0, 1000.0, 0.0004)
        true_weight = 1.0 * STANDARD_GRAVITY_MPS2
        buoyancy = buoyant_force(1000.0, 0.0004)
        self.assertAlmostEqual(weight, true_weight - buoyancy, places=12)
        self.assertGreater(weight, 0.0)
        rising = apparent_weight(0.2, 1000.0, 0.001)
        self.assertLess(rising, 0.0)

    def test_floating_fraction_and_non_float_report(self):
        ice = floating_equilibrium(917.0, 1000.0)
        self.assertTrue(ice["floats"])
        self.assertAlmostEqual(ice["submerged_fraction"], 0.917, places=15)
        stone = floating_equilibrium(2500.0, 1000.0)
        self.assertFalse(stone["floats"])
        self.assertIsNone(stone["submerged_fraction"])
        neutral = floating_equilibrium(1000.0, 1000.0)
        self.assertFalse(neutral["floats"])
        self.assertIsNone(neutral["submerged_fraction"])

    def test_floating_weight_balance_cross_identity(self):
        density_object = 600.0
        density_fluid = 1000.0
        volume = 0.01
        mass = density_object * volume
        state = floating_equilibrium(density_object, density_fluid)
        displaced = state["submerged_fraction"] * volume
        self.assertAlmostEqual(
            apparent_weight(mass, density_fluid, displaced),
            0.0,
            places=12,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            buoyant_force(0.0, 0.01)
        with self.assertRaises(ValueError):
            buoyant_force(1000.0, -0.01)
        with self.assertRaises(ValueError):
            buoyant_force(1000.0, 0.01, g_mps2=0.0)
        with self.assertRaises(ValueError):
            apparent_weight(0.0, 1000.0, 0.01)
        with self.assertRaises(ValueError):
            apparent_weight(True, 1000.0, 0.01)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            floating_equilibrium(float("nan"), 1000.0)
        with self.assertRaises(ValueError):
            floating_equilibrium(500.0, float("inf"))


if __name__ == "__main__":
    unittest.main()
