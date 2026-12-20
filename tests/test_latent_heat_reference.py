"""Scientific acceptance of latent-heat closed forms."""

import unittest

from ssislib.latent_heat_reference import latent_heat


class LatentHeatReferenceTests(unittest.TestCase):
    def test_heat_hand_identity(self):
        # Caller-supplied illustration L, not a shipped substance table.
        self.assertAlmostEqual(latent_heat(0.25, 334000.0), 83500.0, places=8)

    def test_absorbed_and_released_heat_signs(self):
        self.assertGreater(latent_heat(0.1, 2.26e6), 0.0)
        self.assertLess(latent_heat(0.1, -2.26e6), 0.0)
        self.assertAlmostEqual(latent_heat(0.1, 0.0), 0.0, places=15)

    def test_specific_latent_heat_is_q_over_m(self):
        mass, latent = 1.5, 4.0e5
        heat = latent_heat(mass, latent)
        self.assertAlmostEqual(heat / mass, latent, places=8)
        self.assertAlmostEqual(latent_heat(2.0 * mass, latent), 2.0 * heat, places=8)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            latent_heat(0.0, 1000.0)
        with self.assertRaises(ValueError):
            latent_heat(-0.2, 1000.0)
        with self.assertRaises(ValueError):
            latent_heat(1.0, float("nan"))
        with self.assertRaises(ValueError):
            latent_heat(True, 1000.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            latent_heat(1.0, float("inf"))


if __name__ == "__main__":
    unittest.main()
