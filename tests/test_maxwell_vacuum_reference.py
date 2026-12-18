"""Scientific acceptance of Maxwell vacuum light-speed closed-form reference."""

import math
import unittest

from ssislib.maxwell_vacuum_reference import (
    EPSILON_0,
    MU_0,
    vacuum_light_speed_mps,
)


class MaxwellVacuumReferenceTests(unittest.TestCase):
    def test_default_vacuum_c_near_si_exact(self):
        c = vacuum_light_speed_mps()
        # CODATA μ₀, ε₀ recover SI c to better than 1e-8 relative.
        self.assertAlmostEqual(c / 299792458.0, 1.0, places=8)
        self.assertAlmostEqual(c, 1.0 / math.sqrt(MU_0 * EPSILON_0), places=12)

    def test_custom_mu_epsilon(self):
        # Geometric units: μ₀ = ε₀ = 1 → c = 1.
        self.assertAlmostEqual(vacuum_light_speed_mps(mu0=1.0, epsilon0=1.0), 1.0, places=15)

    def test_invalid_domains(self):
        with self.assertRaises(ValueError):
            vacuum_light_speed_mps(mu0=0.0)
        with self.assertRaises(ValueError):
            vacuum_light_speed_mps(epsilon0=-1.0)
        with self.assertRaises(ValueError):
            vacuum_light_speed_mps(mu0=float("inf"))


if __name__ == "__main__":
    unittest.main()
