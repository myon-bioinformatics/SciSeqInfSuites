"""Tests for ssislib.music_network (Probe + Assignment→Plan)."""

from __future__ import annotations

import math
import unittest

from ssislib.music_network import (
    expression_from_sensor,
    midi_note_name,
    probe_link,
    probe_tone_link,
    resolve_assignment_plan,
)
from ssislib.wave import sample_wave


class MusicNetworkTests(unittest.TestCase):
    def test_midi_note_name(self) -> None:
        self.assertEqual(midi_note_name(60), "C4")
        self.assertEqual(midi_note_name(69), "A4")
        self.assertEqual(midi_note_name(0), "C-1")
        with self.assertRaises(ValueError):
            midi_note_name(128)

    def test_probe_tone_link_matches_self(self) -> None:
        rate, n, hz = 8000, 1024, 440.0
        wave = sample_wave(
            [{"frequency_hz": hz, "amplitude": 0.5}],
            sample_rate_hz=rate,
            samples=n,
        )
        result = probe_tone_link(
            frequency_hz=hz,
            observed=wave["values"],
            sample_rate_hz=rate,
        )
        self.assertTrue(result["connected"])
        self.assertTrue(result["match"])
        self.assertTrue(result["audio_probe"]["ok"])
        self.assertAlmostEqual(result["compare"]["rmse"], 0.0, places=12)

    def test_probe_rejects_silence_and_detune(self) -> None:
        rate, n, hz = 8000, 1024, 440.0
        silent = probe_tone_link(
            frequency_hz=hz,
            observed=[0.0] * n,
            sample_rate_hz=rate,
        )
        self.assertFalse(silent["connected"])
        self.assertFalse(silent["audio_probe"]["not_silent"])

        other = sample_wave(
            [{"frequency_hz": 523.25, "amplitude": 0.5}],
            sample_rate_hz=rate,
            samples=n,
        )
        detuned = probe_tone_link(
            frequency_hz=hz,
            observed=other["values"],
            sample_rate_hz=rate,
            hz_tol=2.0,
            max_rmse=0.02,
            min_cosine=0.99,
        )
        self.assertFalse(detuned["connected"])

    def test_probe_link_requires_exactly_one_reference_source(self) -> None:
        with self.assertRaises(ValueError):
            probe_link([0.1, 0.2])
        with self.assertRaises(ValueError):
            probe_link(
                [0.1, 0.2],
                reference=[0.1, 0.2],
                components=[{"frequency_hz": 100.0, "amplitude": 0.1}],
            )

    def test_resolve_assignment_plan(self) -> None:
        assignments = [
            {"button": 0, "midi": 60, "channel": 0, "voice": "piano"},
            {"button": 1, "midi": 64, "channel": 0, "voice": "piano"},
        ]
        events = [
            {"ref": 1, "start_us": 250_000, "duration_us": 250_000, "velocity": 0.7},
            {"ref": 0, "start_us": 0, "duration_us": 250_000, "velocity": 0.8},
        ]
        plan = resolve_assignment_plan(assignments, events)
        self.assertEqual([row["midi"] for row in plan], [60, 64])
        self.assertEqual([row["note"] for row in plan], ["C4", "E4"])
        self.assertEqual(plan[0]["start_us"], 0)
        self.assertEqual(plan[0]["voice"], "piano")
        self.assertEqual(plan[1]["velocity"], 0.7)

    def test_resolve_rejects_unassigned_and_duplicate_buttons(self) -> None:
        with self.assertRaises(ValueError):
            resolve_assignment_plan(
                [{"button": 0, "midi": 60}],
                [{"ref": 9, "start_us": 0, "duration_us": 1000}],
            )
        with self.assertRaises(ValueError):
            resolve_assignment_plan(
                [{"button": 0, "midi": 60}, {"button": 0, "midi": 61}],
                [{"ref": 0, "start_us": 0, "duration_us": 1000}],
            )

    def test_expression_from_sensor_maps_dwell_hits_and_proximity(self) -> None:
        quiet = expression_from_sensor(dwell_s=0.0, hit_count=0, proximity=0.0, approach=0.0)
        self.assertTrue(0.0 < quiet["velocity"] < 0.5)
        self.assertFalse(quiet["gate"])
        self.assertEqual(quiet["aftertouch"], 0)

        hot = expression_from_sensor(dwell_s=2.0, hit_count=8, proximity=1.0, approach=0.5)
        self.assertGreater(hot["velocity"], 0.9)
        self.assertTrue(hot["gate"])
        self.assertEqual(hot["aftertouch"], 127)
        self.assertEqual(hot["cc"]["11"], 127)

        mid = expression_from_sensor(dwell_s=0.5, hit_count=0, proximity=0.5, approach=0.1)
        self.assertAlmostEqual(mid["velocity"], 0.5, delta=0.05)
        self.assertEqual(mid["aftertouch"], 64)

    def test_expression_from_sensor_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            expression_from_sensor(dwell_s=-1)
        with self.assertRaises(ValueError):
            expression_from_sensor(proximity=1.5)
        with self.assertRaises(ValueError):
            expression_from_sensor(hit_count=-1)


if __name__ == "__main__":
    unittest.main()
