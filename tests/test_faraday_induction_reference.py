"""Scientific acceptance of Faraday electromagnetic-induction closed-form references."""

import math
import unittest

from ssislib.faraday_induction_reference import (
    VIDEO_B_TESLA,
    VIDEO_LENGTH_M,
    VIDEO_N_TURNS,
    ac_generator_emf,
    faraday_emf,
    generator_flux,
    inductor_emf,
    inductor_stored_energy,
    lenz_emf_sign,
    motional_emf,
    mutual_inductor_energy,
    solenoid_inductance,
    uniform_flux,
)
from ssislib.maxwell_vacuum_reference import MU_0


class FaradayInductionReferenceTests(unittest.TestCase):
    def test_uniform_flux_thumbnail_theta_40_deg(self):
        # Infographic: θ = 40°, Φ = 0.76 B A (cos 40° ≈ 0.766).
        theta = math.radians(40.0)
        flux = uniform_flux(1.0, 1.0, theta)
        self.assertAlmostEqual(math.cos(theta), 0.766044443118978, places=12)
        self.assertAlmostEqual(flux, math.cos(theta), places=15)
        self.assertAlmostEqual(flux, 0.766, places=3)
        self.assertEqual(round(flux, 2), 0.77)

    def test_faraday_emf_n_equals_eight(self):
        self.assertEqual(VIDEO_N_TURNS, 8)
        self.assertAlmostEqual(faraday_emf(VIDEO_N_TURNS, 0.25), -2.0, places=15)

    def test_still_magnet_zero_flux_rate_gives_zero_emf(self):
        self.assertEqual(faraday_emf(VIDEO_N_TURNS, 0.0), 0.0)
        self.assertEqual(lenz_emf_sign(0.0), 0)

    def test_lenz_sign_rule(self):
        self.assertEqual(lenz_emf_sign(1.5), -1)
        self.assertEqual(lenz_emf_sign(-0.4), 1)
        self.assertLess(faraday_emf(VIDEO_N_TURNS, 0.3), 0.0)
        self.assertGreater(faraday_emf(VIDEO_N_TURNS, -0.3), 0.0)

    def test_motional_emf_video_signed_speeds(self):
        self.assertEqual(VIDEO_B_TESLA, 0.5)
        self.assertEqual(VIDEO_LENGTH_M, 0.2)
        # 0.5 × 0.2 × 2.20 m/s = 0.22 V
        self.assertAlmostEqual(
            motional_emf(VIDEO_B_TESLA, VIDEO_LENGTH_M, 2.20),
            0.22,
            places=15,
        )
        # 0.5 × 0.2 × (−1.54 m/s) = −0.154 V, displayed as −0.15 V
        signed = motional_emf(VIDEO_B_TESLA, VIDEO_LENGTH_M, -1.54)
        self.assertAlmostEqual(signed, -0.154, places=15)
        self.assertAlmostEqual(signed, -0.15, places=2)

    def test_solenoid_inductance_reuses_maxwell_mu0(self):
        n, area, length = 8.0, 0.01, 0.2
        expected = MU_0 * n * n * area / length
        self.assertAlmostEqual(
            solenoid_inductance(n, area, length),
            expected,
            places=18,
        )
        self.assertAlmostEqual(
            solenoid_inductance(n, area, length, mu0=MU_0),
            expected,
            places=18,
        )

    def test_inductor_emf_opposes_current_change(self):
        self.assertAlmostEqual(inductor_emf(0.5, 2.0), -1.0, places=15)
        self.assertEqual(inductor_emf(0.5, 0.0), 0.0)

    def test_ac_generator_thumbnail_and_peak_identity(self):
        n = float(VIDEO_N_TURNS)
        b = VIDEO_B_TESLA
        area = 0.04
        omega = 10.0
        # Thumbnail: ωt = 72°, ε = 0.95 ε_max (sin 72° ≈ 0.951).
        phase = math.radians(72.0)
        time_s = phase / omega
        emf_max = n * b * area * omega
        emf = ac_generator_emf(n, b, area, omega, time_s)
        self.assertAlmostEqual(math.sin(phase), 0.9510565162951535, places=12)
        self.assertAlmostEqual(emf / emf_max, math.sin(phase), places=15)
        self.assertAlmostEqual(emf / emf_max, 0.95, places=2)
        peak_time = (math.pi / 2.0) / omega
        self.assertAlmostEqual(
            ac_generator_emf(n, b, area, omega, peak_time),
            emf_max,
            places=12,
        )

    def test_generator_faraday_identity(self):
        n, b, area, omega = 8.0, 0.5, 0.04, 6.0
        for time_s in (0.0, 0.05, 0.2, 0.4):
            flux = generator_flux(b, area, omega, time_s)
            self.assertAlmostEqual(flux, b * area * math.cos(omega * time_s), places=15)
            dphi_dt = -b * area * omega * math.sin(omega * time_s)
            self.assertAlmostEqual(
                ac_generator_emf(n, b, area, omega, time_s),
                faraday_emf(n, dphi_dt),
                places=12,
            )

    def test_inductor_energy_and_passive_mutual_bound(self):
        self.assertAlmostEqual(inductor_stored_energy(2.0, 3.0), 9.0, places=15)
        self.assertAlmostEqual(inductor_stored_energy(2.0, -3.0), 9.0, places=15)
        energy = mutual_inductor_energy(2.0, 2.0, 1.0, 1.0, -1.0)
        self.assertAlmostEqual(energy, 1.0, places=15)
        self.assertGreaterEqual(mutual_inductor_energy(1.0, 1.0, 1.0, 2.0, -2.0), 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            uniform_flux(1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            uniform_flux(float("nan"), 1.0, 0.0)
        with self.assertRaises(ValueError):
            faraday_emf(0.0, 1.0)
        with self.assertRaises(ValueError):
            faraday_emf(VIDEO_N_TURNS, float("inf"))
        with self.assertRaises(ValueError):
            faraday_emf(True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lenz_emf_sign(float("-inf"))
        with self.assertRaises(ValueError):
            motional_emf(0.5, -0.2, 1.0)
        with self.assertRaises(ValueError):
            solenoid_inductance(8.0, 0.01, 0.0)
        with self.assertRaises(ValueError):
            solenoid_inductance(8.0, 0.01, 0.2, mu0=0.0)
        with self.assertRaises(ValueError):
            inductor_emf(-1.0, 1.0)
        with self.assertRaises(ValueError):
            inductor_stored_energy(0.0, 1.0)
        with self.assertRaises(ValueError):
            mutual_inductor_energy(1.0, 1.0, 1.1, 1.0, 1.0)
        with self.assertRaises(ValueError):
            generator_flux(0.5, 0.04, float("nan"), 0.0)
        with self.assertRaises(ValueError):
            ac_generator_emf(8.0, 0.5, 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            ac_generator_emf(8.0, 1e308, 1e308, 1e308, math.pi / 2.0)


if __name__ == "__main__":
    unittest.main()
