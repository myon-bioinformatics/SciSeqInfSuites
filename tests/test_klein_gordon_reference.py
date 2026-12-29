"""Scientific acceptance of Klein-Gordon dispersion closed-form reference."""

import math
import unittest

from ssislib.exam_science_common import C_LIGHT
from ssislib.klein_gordon_reference import (
    HBAR_J_S,
    compton_wavenumber,
    dispersion_omega,
    energy_momentum_residual,
    group_velocity,
    phase_group_product,
    phase_velocity,
    tweet_example_velocities,
)


class KleinGordonReferenceTests(unittest.TestCase):
    def test_massless_dispersion_and_light_speed(self):
        c = 2.5
        for k in (0.25, -1.5, 3.0):
            omega = dispersion_omega(k, mass=0.0, c=c, hbar=1.0)
            self.assertAlmostEqual(omega, c * abs(k), places=15)
            self.assertAlmostEqual(phase_velocity(k, mass=0.0, c=c), math.copysign(c, k), places=15)
            self.assertAlmostEqual(group_velocity(k, mass=0.0, c=c), math.copysign(c, k), places=15)
            self.assertAlmostEqual(phase_group_product(k, mass=0.0, c=c), c * c, places=15)

    def test_massive_phase_group_product_is_c_squared(self):
        c = 1.7
        hbar = 0.5
        mass = 2.0
        for k in (0.1, -0.3, 1.0, 4.0):
            product = phase_group_product(k, mass=mass, c=c, hbar=hbar)
            self.assertAlmostEqual(product, c * c, places=12)
            omega = dispersion_omega(k, mass=mass, c=c, hbar=hbar)
            rest = mass * c * c / hbar
            self.assertAlmostEqual(omega * omega, (c * k) ** 2 + rest * rest, places=12)

    def test_energy_momentum_identity_from_dispersion(self):
        # Natural units: E = ℏ ω, p = ℏ k → residual of E² − p²c² − m²c⁴ is 0.
        mass, c, hbar = 1.25, 1.0, 1.0
        for k in (-2.0, -0.5, 0.0, 0.75, 3.0):
            omega = dispersion_omega(k, mass=mass, c=c, hbar=hbar)
            energy = hbar * omega
            momentum = hbar * k
            residual = energy_momentum_residual(energy, momentum, mass=mass, c=c)
            self.assertAlmostEqual(residual, 0.0, places=12)

    def test_compton_wavenumber(self):
        self.assertAlmostEqual(compton_wavenumber(2.0, c=3.0, hbar=4.0), 1.5, places=15)
        self.assertAlmostEqual(compton_wavenumber(0.0, c=C_LIGHT, hbar=HBAR_J_S), 0.0, places=15)

    def test_tweet_example_near_half_and_sqrt_two(self):
        row = tweet_example_velocities(mass=1.0, c=1.0, hbar=1.0)
        self.assertAlmostEqual(row["group_over_c"], 1.0 / math.sqrt(2.0), places=15)
        self.assertAlmostEqual(row["phase_over_c"], math.sqrt(2.0), places=15)
        self.assertAlmostEqual(row["phase_group_product"], 1.0, places=15)
        self.assertAlmostEqual(row["k"], compton_wavenumber(1.0), places=15)
        # Tweet display rounding: ~0.71c packet, ~1.41c crests.
        self.assertAlmostEqual(row["group_over_c"], 0.71, places=2)
        self.assertAlmostEqual(row["phase_over_c"], 1.41, places=2)

    def test_group_velocity_at_rest_is_zero(self):
        self.assertAlmostEqual(group_velocity(0.0, mass=1.0, c=2.0, hbar=0.5), 0.0, places=15)
        self.assertAlmostEqual(
            dispersion_omega(0.0, mass=1.0, c=2.0, hbar=0.5),
            1.0 * 2.0 * 2.0 / 0.5,
            places=15,
        )

    def test_invalid_domains(self):
        with self.assertRaises(ValueError):
            dispersion_omega(1.0, mass=-1.0)
        with self.assertRaises(ValueError):
            dispersion_omega(1.0, c=0.0)
        with self.assertRaises(ValueError):
            dispersion_omega(1.0, hbar=-0.1)
        with self.assertRaises(ValueError):
            dispersion_omega(float("inf"))
        with self.assertRaises(ValueError):
            phase_velocity(0.0, mass=1.0)
        with self.assertRaises(ValueError):
            group_velocity(0.0, mass=0.0)
        with self.assertRaises(ValueError):
            energy_momentum_residual(1.0, 1.0, mass=-1.0)
        with self.assertRaises(ValueError):
            tweet_example_velocities(mass=0.0)
        with self.assertRaises(ValueError):
            compton_wavenumber(1.0, hbar=0.0)


if __name__ == "__main__":
    unittest.main()
