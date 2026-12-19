"""Tests for ssislib.belt_launcher_reference."""

from __future__ import annotations

import math
import unittest

from ssislib.belt_launcher_reference import (
    DEFAULT_MAGAZINE,
    DEFAULT_PITCH_M,
    DEFAULT_SPROCKET_RADIUS_M,
    belt_cycle_state,
    belt_speed_mps,
    empty_time_s,
    feed_jam,
    one_shot_launch,
    rate_of_fire_hz,
    remaining_loaded,
    shot_period_s,
    shot_time_s,
)
from ssislib.spring_launch_reference import analytic_launch


class BeltLauncherReferenceTests(unittest.TestCase):
    def test_period_times_rate_is_one(self) -> None:
        speed = belt_speed_mps(8.0, sprocket_radius_m=0.02)
        period = shot_period_s(speed, pitch_m=0.04)
        rate = rate_of_fire_hz(speed, pitch_m=0.04)
        self.assertAlmostEqual(period * rate, 1.0, places=15)
        self.assertAlmostEqual(speed, 0.16, places=15)

    def test_shot_times_equally_spaced(self) -> None:
        t0, period = 0.25, 0.1
        times = [shot_time_s(n, t0_s=t0, period_s=period) for n in range(6)]
        self.assertAlmostEqual(times[0], t0, places=15)
        for prev, nxt in zip(times, times[1:]):
            self.assertAlmostEqual(nxt - prev, period, places=15)

    def test_remaining_decreases_by_one_then_stays_zero(self) -> None:
        magazine = 4
        for n_fired in range(magazine):
            self.assertEqual(remaining_loaded(n_fired, magazine), magazine - n_fired)
        self.assertEqual(remaining_loaded(magazine, magazine), 0)
        self.assertEqual(remaining_loaded(magazine + 3, magazine), 0)

        omega, pitch, radius, t0 = 10.0, 0.05, 0.02, 0.0
        speed = belt_speed_mps(omega, sprocket_radius_m=radius)
        period = shot_period_s(speed, pitch_m=pitch)
        for n in range(magazine):
            row = belt_cycle_state(
                shot_time_s(n, t0_s=t0, period_s=period),
                omega_rad_s=omega,
                magazine=magazine,
                pitch_m=pitch,
                sprocket_radius_m=radius,
                t0_s=t0,
            )
            self.assertEqual(row["shots_fired"], n + 1)
            self.assertEqual(row["remaining"], magazine - (n + 1))
        after = belt_cycle_state(
            empty_time_s(magazine, period, t0) + 5.0 * period,
            omega_rad_s=omega,
            magazine=magazine,
            pitch_m=pitch,
            sprocket_radius_m=radius,
            t0_s=t0,
        )
        self.assertEqual(after["shots_fired"], magazine)
        self.assertEqual(after["remaining"], 0)
        self.assertIsNone(after["next_shot_time_s"])

    def test_empty_magazine_fires_zero_more(self) -> None:
        self.assertEqual(remaining_loaded(0, 0), 0)
        self.assertEqual(remaining_loaded(5, 0), 0)
        row = belt_cycle_state(
            10.0,
            omega_rad_s=4.0,
            magazine=0,
            pitch_m=DEFAULT_PITCH_M,
            sprocket_radius_m=DEFAULT_SPROCKET_RADIUS_M,
        )
        self.assertEqual(row["shots_fired"], 0)
        self.assertEqual(row["remaining"], 0)
        self.assertIsNone(row["next_shot_time_s"])
        self.assertEqual(empty_time_s(0, 0.2, t0_s=1.5), 1.5)

    def test_jam_gate_around_threshold(self) -> None:
        self.assertFalse(feed_jam(feed_angle_deg=29.9, max_feed_angle_deg=30.0))
        self.assertFalse(feed_jam(feed_angle_deg=30.0, max_feed_angle_deg=30.0))
        self.assertTrue(feed_jam(feed_angle_deg=30.1, max_feed_angle_deg=30.0))

    def test_one_shot_launch_matches_analytic_launch(self) -> None:
        kwargs = {
            "mass_kg": 0.02,
            "spring_k": 80.0,
            "compression_m": 0.03,
            "natural_length_m": 0.01,
            "gravity": 9.80665,
        }
        wrapped = one_shot_launch(35.0, **kwargs)
        direct = analytic_launch(35.0, **kwargs)
        self.assertEqual(wrapped, direct)

    def test_cycle_state_before_first_shot_and_defaults(self) -> None:
        row = belt_cycle_state(
            -0.1,
            omega_rad_s=5.0,
            magazine=DEFAULT_MAGAZINE,
            pitch_m=DEFAULT_PITCH_M,
            sprocket_radius_m=DEFAULT_SPROCKET_RADIUS_M,
            t0_s=0.0,
        )
        self.assertEqual(row["shots_fired"], 0)
        self.assertEqual(row["remaining"], DEFAULT_MAGAZINE)
        self.assertEqual(row["next_shot_time_s"], 0.0)
        self.assertAlmostEqual(row["belt_speed_mps"], 5.0 * DEFAULT_SPROCKET_RADIUS_M)
        last = empty_time_s(DEFAULT_MAGAZINE, row["period_s"])
        self.assertAlmostEqual(
            last,
            shot_time_s(DEFAULT_MAGAZINE - 1, t0_s=0.0, period_s=row["period_s"]),
            places=15,
        )

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            belt_speed_mps(1.0, sprocket_radius_m=0.0)
        with self.assertRaises(ValueError):
            shot_period_s(0.0)
        with self.assertRaises(ValueError):
            shot_period_s(-0.2)
        with self.assertRaises(ValueError):
            rate_of_fire_hz(0.0)
        with self.assertRaises(ValueError):
            shot_time_s(-1, t0_s=0.0, period_s=0.1)
        with self.assertRaises(ValueError):
            remaining_loaded(-1, 10)
        with self.assertRaises(ValueError):
            remaining_loaded(0, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            feed_jam(feed_angle_deg=math.nan, max_feed_angle_deg=30.0)
        with self.assertRaises(ValueError):
            empty_time_s(3, 0.0)
        with self.assertRaises(ValueError):
            one_shot_launch(0.0)
        with self.assertRaises(ValueError):
            belt_cycle_state(
                0.0,
                omega_rad_s=-1.0,
                magazine=4,
                pitch_m=0.03,
                sprocket_radius_m=0.02,
            )
        with self.assertRaises(ValueError):
            belt_cycle_state(
                0.0,
                omega_rad_s=1.0,
                magazine=4.0,  # type: ignore[arg-type]
                pitch_m=0.03,
                sprocket_radius_m=0.02,
            )


if __name__ == "__main__":
    unittest.main()
