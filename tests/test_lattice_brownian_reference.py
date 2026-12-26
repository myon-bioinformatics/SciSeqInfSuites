"""Scientific acceptance of lattice Brownian closed forms."""

from __future__ import annotations

import math, unittest

from ssislib.calculus import derivative, integrate_simpson
from ssislib.exam_science_wave_induced_loop_jeans import einstein_smoluchowski_diffusion
from ssislib.lattice_brownian_reference import (
    absorbing_barrier_density,
    barrier_hitting_probability,
    barrier_survival_probability,
    brownian_barrier_reference,
    brownian_transition_density,
    first_passage_density,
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

    def test_unit_lattice_matches_one_dimensional_diffusion(self) -> None:
        self.assertAlmostEqual(
            matched_diffusion_coefficient(dimension=1, step_length_m=1.0, step_time_s=1.0),
            0.5,
            places=12,
        )

    def test_barrier_survival_and_hitting_sum_to_one(self) -> None:
        row = brownian_barrier_reference(1.0, start_m=1.0, position_m=0.4, diffusivity_m2_s=0.5)
        self.assertAlmostEqual(row["survival_probability"] + row["hitting_probability"], 1.0, places=12)
        self.assertAlmostEqual(row["probability_gap"], 0.0, places=12)
        self.assertAlmostEqual(barrier_survival_probability(0.0, start_m=1.0), 1.0, places=12)
        self.assertGreater(row["absorbing_density_per_m"], 0.0)
        self.assertLess(
            row["absorbing_density_per_m"],
            brownian_transition_density(1.0, 0.4 - 1.0, diffusivity_m2_s=0.5),
        )

    def test_rare_hitting_probability_and_near_wall_density_do_not_cancel(self) -> None:
        self.assertEqual(barrier_hitting_probability(0.0), 0.0)
        self.assertEqual(barrier_survival_probability(1.0, start_m=10.0), 1.0)
        rare = barrier_hitting_probability(1.0, start_m=10.0)
        self.assertGreater(rare, 0.0)
        self.assertTrue(math.isclose(rare, math.erfc(10 / math.sqrt(2)), rel_tol=1e-12))
        position = 1.0e-20
        density = absorbing_barrier_density(1.0, position)
        first_order = 2 * position * brownian_transition_density(1.0, 1.0)
        self.assertGreater(density, 0.0)
        self.assertTrue(math.isclose(density, first_order, rel_tol=1e-12))

    def test_reflection_density_matches_the_closed_survival(self) -> None:
        survival = barrier_survival_probability(1.0, start_m=1.0, diffusivity_m2_s=0.5)
        mass = integrate_simpson(
            lambda position: absorbing_barrier_density(
                1.0,
                position,
                start_m=1.0,
                diffusivity_m2_s=0.5,
            ),
            1.0e-4,
            12.0,
            steps=400,
        )
        self.assertAlmostEqual(mass, survival, places=4)

    def test_first_passage_integrates_to_the_hitting_probability(self) -> None:
        hitting = barrier_hitting_probability(2.0, start_m=1.0, diffusivity_m2_s=0.5)
        mass = integrate_simpson(
            lambda time: first_passage_density(time, start_m=1.0, diffusivity_m2_s=0.5),
            1.0e-3,
            2.0,
            steps=400,
        )
        self.assertAlmostEqual(mass, hitting, places=3)

    def test_survival_derivative_is_minus_the_first_passage_density(self) -> None:
        slope = derivative(
            lambda time: barrier_survival_probability(time, start_m=1.0, diffusivity_m2_s=0.5),
            1.0,
        )
        density = first_passage_density(1.0, start_m=1.0, diffusivity_m2_s=0.5)
        self.assertAlmostEqual(slope, -density, places=6)

    def test_barrier_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            brownian_transition_density(0.0, 0.0)
        with self.assertRaises(ValueError):
            absorbing_barrier_density(1.0, 0.0)
        with self.assertRaises(ValueError):
            barrier_survival_probability(1.0, start_m=0.0)
        with self.assertRaises(ValueError):
            first_passage_density(-1.0)
        with self.assertRaises(ValueError):
            barrier_hitting_probability(1.0, diffusivity_m2_s=0.0)


if __name__ == "__main__":
    unittest.main()
