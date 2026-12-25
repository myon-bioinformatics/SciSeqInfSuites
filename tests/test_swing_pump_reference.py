"""Tests for ssislib.swing_pump_reference."""

from __future__ import annotations

import math
import unittest

from ssislib.swing_pump_reference import (
    amplitude_after_cycles,
    cycles_to_exceed_double,
    exact_turning_angle,
    length_ratio,
    pendulum_speed,
    small_angle_turning,
    stand_speed,
    swing_pump_state,
)


class SwingPumpReferenceTests(unittest.TestCase):
    def test_bottom_speed_matches_energy(self) -> None:
        length, theta0, gravity = 2.0, 0.2, 9.80665
        speed = pendulum_speed(0.0, theta0, length_m=length, gravity_mps2=gravity)
        self.assertAlmostEqual(speed, math.sqrt(2.0 * gravity * length * (1.0 - math.cos(theta0))), places=12)
        self.assertEqual(pendulum_speed(theta0, theta0, length_m=length), 0.0)

    def test_standing_scales_speed_by_the_length_ratio(self) -> None:
        self.assertAlmostEqual(length_ratio(2.0, 0.2), 2.0 / 1.8, places=15)
        self.assertAlmostEqual(stand_speed(3.0, 2.0, 0.2), 3.0 * 2.0 / 1.8, places=12)

    def test_standing_at_the_bottom_maximizes_the_next_amplitude(self) -> None:
        theta0 = 0.2
        bottom = small_angle_turning(theta0, 0.0, length_m=2.0, delta_length_m=0.2)
        higher = small_angle_turning(theta0, 0.1, length_m=2.0, delta_length_m=0.2)
        top = small_angle_turning(theta0, theta0, length_m=2.0, delta_length_m=0.2)
        self.assertGreater(bottom, higher)
        self.assertAlmostEqual(top, theta0, places=12)
        self.assertAlmostEqual(bottom, (2.0 / 1.8) ** 1.5 * theta0, places=12)

    def test_ten_percent_shortening_passes_double_on_the_fifth_cycle(self) -> None:
        theta0 = 0.15
        four = amplitude_after_cycles(4, theta0_rad=theta0, length_m=2.0, delta_length_m=0.2)
        five = amplitude_after_cycles(5, theta0_rad=theta0, length_m=2.0, delta_length_m=0.2)
        self.assertLess(four, 2.0 * theta0)
        self.assertGreater(five, 2.0 * theta0)
        self.assertEqual(cycles_to_exceed_double(theta0_rad=theta0, length_m=2.0, delta_length_m=0.2), 5)
        gain = (2.0 / 1.8) ** 1.5
        self.assertAlmostEqual(gain, 1.171, places=3)

    def test_exact_turning_angle_stays_near_the_small_angle_result(self) -> None:
        theta0 = math.radians(10.0)
        small = small_angle_turning(theta0, 0.0, length_m=2.0, delta_length_m=0.2)
        exact = exact_turning_angle(theta0, 0.0, length_m=2.0, delta_length_m=0.2)
        self.assertLess(abs(small / exact - 1.0), 0.002)
        state = swing_pump_state(theta0_rad=theta0, length_m=2.0, delta_length_m=0.2, cycles=5)
        self.assertEqual(state["cycles_to_exceed_double"], 5.0)
        self.assertGreater(state["amplitude_ratio"], 2.0)

    def test_rejects_a_stand_longer_than_the_swing(self) -> None:
        with self.assertRaises(ValueError):
            length_ratio(2.0, 2.0)
        with self.assertRaises(ValueError):
            amplitude_after_cycles(-1)
