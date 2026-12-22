"""Closed-form sampling calls the owning reference at each grid point."""

import math
import unittest

from ssislib.closed_form_samples import closed_form_names, sample_closed_form
from ssislib.math_primitives import first_order_relaxation
from ssislib.newton_cooling_reference import newton_cooling_temperature
from ssislib.orbital_speed_reference import circular_orbit_speed, escape_speed


class ClosedFormSampleTests(unittest.TestCase):
    def test_catalog_names_the_owning_scalar_forms(self):
        self.assertEqual(
            closed_form_names(),
            (
                "first_order_relaxation",
                "newton_cooling_temperature",
                "circular_orbit_speed",
                "escape_speed",
            ),
        )

    def test_relaxation_samples_match_the_owner(self):
        row = sample_closed_form(
            "first_order_relaxation",
            start=0.0,
            stop=2.0,
            steps=4,
            parameters={"y0": 1.0, "y_eq": 0.0, "rate": 0.5},
        )
        self.assertEqual(row["along"], "t")
        self.assertEqual(row["x"][0], 0.0)
        self.assertEqual(row["x"][-1], 2.0)
        self.assertEqual(len(row["x"]), 5)
        for abscissa, ordinate in zip(row["x"], row["y"], strict=True):
            self.assertEqual(
                ordinate,
                first_order_relaxation(1.0, 0.0, 0.5, abscissa),
            )

    def test_cooling_and_orbit_samples_match_the_owner(self):
        cooling = sample_closed_form(
            "newton_cooling_temperature",
            start=0.0,
            stop=10.0,
            steps=2,
            along="time_s",
            parameters={
                "initial_k": 300.0,
                "environment_k": 280.0,
                "cooling_constant_per_s": 0.1,
            },
        )
        self.assertEqual(
            cooling["y"][1],
            newton_cooling_temperature(300.0, 280.0, 0.1, cooling["x"][1]),
        )
        orbit = sample_closed_form(
            "circular_orbit_speed",
            start=7.0e6,
            stop=4.2e7,
            steps=3,
            parameters={"central_mass_kg": 5.972e24},
        )
        escape = sample_closed_form(
            "escape_speed",
            start=7.0e6,
            stop=4.2e7,
            steps=3,
            parameters={"central_mass_kg": 5.972e24},
        )
        for index, radius in enumerate(orbit["x"]):
            self.assertEqual(orbit["y"][index], circular_orbit_speed(5.972e24, radius))
            self.assertEqual(escape["y"][index], escape_speed(5.972e24, radius))
            self.assertTrue(math.isclose(escape["y"][index], math.sqrt(2.0) * orbit["y"][index]))

    def test_invalid_requests_are_rejected(self):
        valid = dict(
            start=0.0,
            stop=1.0,
            steps=2,
            parameters={"y0": 1.0, "y_eq": 0.0, "rate": 1.0},
        )
        with self.assertRaises(ValueError):
            sample_closed_form("not-a-form", **valid)
        with self.assertRaises(ValueError):
            sample_closed_form("first_order_relaxation", **{**valid, "steps": 0})
        with self.assertRaises(ValueError):
            sample_closed_form("first_order_relaxation", **{**valid, "stop": 0.0})
        with self.assertRaises(ValueError):
            sample_closed_form(
                "first_order_relaxation",
                **{**valid, "along": "time_s"},
            )
        with self.assertRaises(ValueError):
            sample_closed_form(
                "first_order_relaxation",
                start=0.0,
                stop=1.0,
                steps=2,
                parameters={"y0": 1.0, "y_eq": 0.0},
            )
        with self.assertRaises(ValueError):
            sample_closed_form(
                "first_order_relaxation",
                start=-1.0,
                stop=1.0,
                steps=2,
                parameters={"y0": 1.0, "y_eq": 0.0, "rate": 1.0},
            )
