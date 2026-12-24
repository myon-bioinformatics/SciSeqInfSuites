"""Scientific acceptance of lattice Brownian closed forms."""

from __future__ import annotations

import math, unittest

from ssislib.exam_science_wave_induced_loop_jeans import einstein_smoluchowski_diffusion
from ssislib.lattice_brownian_reference import (
    lattice_brownian_reference,
    lattice_mean_squared_displacement,
    local_return_asymptotic,
    matched_diffusion_coefficient,
)


class LatticeBrownianReferenceTests(unittest.TestCase):
    def test_lattice_mean_square_is_steps_times_length_squared(self) -> None:
        self.assertEqual(lattice_mean_squared_displacement(0), 0.0)
        self.assertEqual(lattice_mean_squared_displacement(20), 20.0)
        self.assertAlmostEqual(
            lattice_mean_squared_displacement(5, step_length_m=0.2),
            5 * 0.2 * 0.2,
            places=12,
        )

    def test_matched_diffusion_recovers_the_lattice_mean_square(self) -> None:
        row = lattice_brownian_reference(20, dimension=2, step_time_s=0.5)
        self.assertAlmostEqual(row["lattice_msd_m2"], 20.0, places=12)
        self.assertAlmostEqual(row["continuum_msd_m2"], row["lattice_msd_m2"], places=12)
        self.assertAlmostEqual(row["msd_gap_m2"], 0.0, places=12)
        diffusion = matched_diffusion_coefficient(dimension=3, step_length_m=2.0, step_time_s=4.0)
        self.assertAlmostEqual(diffusion, 4.0 / (2.0 * 3.0 * 4.0), places=12)

    def test_local_return_asymptotic_matches_the_known_limits(self) -> None:
        half = 40
        self.assertAlmostEqual(
            local_return_asymptotic(1, half),
            1.0 / math.sqrt(math.pi * half),
            places=12,
        )
        self.assertAlmostEqual(
            local_return_asymptotic(2, half),
            1.0 / (math.pi * half),
            places=12,
        )
        self.assertAlmostEqual(
            local_return_asymptotic(3, half),
            2.0 * (3.0 / (4.0 * math.pi * half)) ** 1.5,
            places=12,
        )

    def test_stokes_mean_square_reuses_the_existing_diffusion_model(self) -> None:
        row = lattice_brownian_reference(10, dimension=3, step_time_s=0.1)
        expected = einstein_smoluchowski_diffusion(1.0, dimension=3)["msd_m2"]
        self.assertAlmostEqual(row["stokes_msd_m2"], expected, places=12)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            lattice_mean_squared_displacement(-1)
        with self.assertRaises(ValueError):
            lattice_mean_squared_displacement(True)
        with self.assertRaises(ValueError):
            matched_diffusion_coefficient(dimension=0)
        with self.assertRaises(ValueError):
            local_return_asymptotic(2, 0)
        with self.assertRaises(ValueError):
            lattice_mean_squared_displacement(3, step_length_m=0.0)


if __name__ == "__main__":
    unittest.main()
