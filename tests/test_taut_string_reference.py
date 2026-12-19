"""Tests for ssislib.taut_string_reference."""

from __future__ import annotations

import math, unittest

from ssislib.taut_string_reference import (
    center_of_mass_velocity,
    string_slacks_after,
    taut_impulse_elastic,
    taut_impulse_via_collision,
)


class TautStringReferenceTests(unittest.TestCase):
    def test_todai_numbers_u1_minus_half_u2_plus_half(self) -> None:
        v1 = 4.0
        state = taut_impulse_elastic(v1)
        self.assertAlmostEqual(state["u1"], -0.5 * v1, places=12)
        self.assertAlmostEqual(state["u2"], 0.5 * v1, places=12)
        self.assertAlmostEqual(state["impulse"], -1.5 * v1, places=12)

    def test_center_of_mass_velocity_is_invariant(self) -> None:
        v1, v2 = 4.0, 0.0
        before = center_of_mass_velocity(v1, v2, mass1=1.0, mass2=3.0)
        self.assertAlmostEqual(before, v1 / 4.0, places=12)
        for solver in (taut_impulse_elastic, taut_impulse_via_collision):
            state = solver(v1, v2, mass1=1.0, mass2=3.0)
            self.assertAlmostEqual(state["center_of_mass_velocity_before"], before, places=12)
            self.assertAlmostEqual(state["center_of_mass_velocity_after"], before, places=12)

    def test_kinetic_energy_conserved_for_unit_restitution(self) -> None:
        for solver in (taut_impulse_elastic, taut_impulse_via_collision):
            state = solver(5.0, -1.0, mass1=2.0, mass2=3.0)
            self.assertAlmostEqual(
                state["kinetic_energy_before"],
                state["kinetic_energy_after"],
                places=12,
            )
            self.assertGreater(state["kinetic_energy_before"], 0.0)

    def test_collision_path_matches_energy_momentum_solution(self) -> None:
        cases = (
            (4.0, 0.0, 1.0, 3.0),
            (3.0, -1.0, 1.0, 3.0),
            (2.5, 0.5, 2.0, 5.0),
            (-1.0, -4.0, 1.5, 0.5),
        )
        for v1, v2, mass1, mass2 in cases:
            elastic = taut_impulse_elastic(v1, v2, mass1=mass1, mass2=mass2)
            via = taut_impulse_via_collision(v1, v2, mass1=mass1, mass2=mass2)
            for key in (
                "u1",
                "u2",
                "impulse",
                "kinetic_energy_before",
                "kinetic_energy_after",
                "center_of_mass_velocity_before",
                "center_of_mass_velocity_after",
            ):
                self.assertAlmostEqual(elastic[key], via[key], places=12)

    def test_string_slacks_after_elastic_impulse(self) -> None:
        state = taut_impulse_elastic(4.0)
        self.assertTrue(string_slacks_after(state["u1"], state["u2"]))
        self.assertTrue(string_slacks_after(-2.0, 2.0))
        self.assertFalse(string_slacks_after(1.0, 0.0))
        self.assertFalse(string_slacks_after(1.0, 1.0))

    def test_defaults_match_exam_mass_ratio(self) -> None:
        defaulted = taut_impulse_elastic(2.0)
        explicit = taut_impulse_elastic(2.0, 0.0, mass1=1.0, mass2=3.0)
        self.assertEqual(defaulted, explicit)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            taut_impulse_elastic(math.nan)
        with self.assertRaises(ValueError):
            taut_impulse_elastic(1.0, math.inf)
        with self.assertRaises(ValueError):
            taut_impulse_elastic(1.0, mass1=0.0)
        with self.assertRaises(ValueError):
            taut_impulse_elastic(1.0, mass2=-3.0)
        with self.assertRaises(ValueError):
            taut_impulse_elastic(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            taut_impulse_elastic(0.0, 0.0)
        with self.assertRaises(ValueError):
            taut_impulse_elastic(-1.0, 0.0)
        with self.assertRaises(ValueError):
            taut_impulse_via_collision(1.0, 1.0)
        with self.assertRaises(ValueError):
            taut_impulse_via_collision(math.nan)
        with self.assertRaises(ValueError):
            center_of_mass_velocity(1.0, 0.0, mass1=0.0, mass2=3.0)
        with self.assertRaises(ValueError):
            center_of_mass_velocity(math.nan, 0.0, mass1=1.0, mass2=3.0)
        with self.assertRaises(ValueError):
            string_slacks_after(math.nan, 0.0)


if __name__ == "__main__":
    unittest.main()
