"""Scientific acceptance of special-relativistic energy closed forms."""

import math, unittest

from ssislib.exam_science_catalog import relativistic_constant_force, relativistic_muon_decay
from ssislib.exam_science_common import C_LIGHT, M_ELECTRON
from ssislib.nuclear_binding_reference import mass_energy
from ssislib.relativistic_energy_reference import (
    lorentz_gamma_from_beta,
    lorentz_gamma_from_momentum,
    lorentz_gamma_from_speed,
    relativistic_kinetic_energy_from_momentum,
    relativistic_kinetic_energy_from_speed,
    relativistic_total_energy_from_momentum,
    relativistic_total_energy_from_speed,
)


class RelativisticEnergyReferenceTests(unittest.TestCase):
    def test_rest_limit_and_energy_momentum_identity(self):
        self.assertEqual(lorentz_gamma_from_speed(0.0), 1.0)
        self.assertEqual(relativistic_kinetic_energy_from_speed(M_ELECTRON, 0.0), 0.0)
        self.assertEqual(relativistic_kinetic_energy_from_momentum(0.0, M_ELECTRON), 0.0)
        slow = 1.0
        kinetic = relativistic_kinetic_energy_from_speed(M_ELECTRON, slow)
        self.assertGreater(kinetic, 0.0)
        self.assertAlmostEqual(kinetic, 0.5 * M_ELECTRON * slow * slow, delta=1e-40)
        momentum = M_ELECTRON * slow
        from_momentum = relativistic_kinetic_energy_from_momentum(momentum, M_ELECTRON)
        self.assertGreater(from_momentum, 0.0)
        self.assertAlmostEqual(from_momentum, momentum * momentum / (2.0 * M_ELECTRON), delta=1e-40)
        self.assertEqual(
            relativistic_total_energy_from_speed(M_ELECTRON, 0.0),
            mass_energy(M_ELECTRON),
        )
        speed = 0.6 * C_LIGHT
        gamma = lorentz_gamma_from_speed(speed)
        self.assertAlmostEqual(gamma, 1.25, places=12)
        momentum = gamma * M_ELECTRON * speed
        self.assertAlmostEqual(lorentz_gamma_from_momentum(momentum, M_ELECTRON), gamma, places=12)
        total = relativistic_total_energy_from_momentum(momentum, M_ELECTRON)
        self.assertAlmostEqual(total, relativistic_total_energy_from_speed(M_ELECTRON, speed), delta=1e-28)
        kinetic = relativistic_kinetic_energy_from_momentum(momentum, M_ELECTRON)
        self.assertAlmostEqual(
            kinetic,
            relativistic_kinetic_energy_from_speed(M_ELECTRON, speed),
            delta=1e-28,
        )
        rest = mass_energy(M_ELECTRON)
        self.assertAlmostEqual(total * total, rest * rest + (momentum * C_LIGHT) ** 2, delta=1e-26)

    def test_exam_gamma_uses_the_closed_form(self):
        force = relativistic_constant_force()
        self.assertEqual(
            force["lorentz_gamma"],
            lorentz_gamma_from_momentum(force["momentum_kg_mps"], 1.6726e-27),
        )
        muon = relativistic_muon_decay()
        self.assertEqual(muon["lorentz_gamma"], lorentz_gamma_from_beta(0.995))
        self.assertAlmostEqual(muon["lorentz_gamma"], 1.0 / math.sqrt(1.0 - 0.995 ** 2), places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            lorentz_gamma_from_beta(1.0)
        with self.assertRaises(ValueError):
            lorentz_gamma_from_speed(C_LIGHT)
        with self.assertRaises(ValueError):
            lorentz_gamma_from_momentum(1.0, 0.0)
        with self.assertRaises(ValueError):
            relativistic_kinetic_energy_from_speed(M_ELECTRON, True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
