"""Tests for ssislib.audio_probe."""

from __future__ import annotations

import math
import unittest

from ssislib.audio_probe import verify_audio_probe


class AudioProbeTests(unittest.TestCase):
    def test_verify_audio_probe_passes_on_440hz_and_fails_on_silence_or_detune(self) -> None:
        rate = 8000
        tone_440 = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / rate) for i in range(1024)]
        ok = verify_audio_probe(tone_440, rate=rate, expected_hz=440.0, hz_tol=2.0)
        self.assertTrue(ok["ok"])
        self.assertTrue(ok["not_silent"])
        self.assertTrue(ok["pitch_ok"])
        self.assertAlmostEqual(float(ok["measured_hz"]), 440.0, delta=1.0)

        detuned = verify_audio_probe(tone_440, rate=rate, expected_hz=523.25, hz_tol=5.0)
        self.assertFalse(detuned["ok"])
        self.assertTrue(detuned["not_silent"])
        self.assertFalse(detuned["pitch_ok"])

        silent = verify_audio_probe([0.0] * 1024, rate=rate, expected_hz=440.0)
        self.assertFalse(silent["ok"])
        self.assertFalse(silent["not_silent"])
        self.assertFalse(silent["pitch_ok"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            verify_audio_probe([])
        with self.assertRaises(ValueError):
            verify_audio_probe([0.1, 0.2], rate=0)
        with self.assertRaises(ValueError):
            verify_audio_probe([0.1, 0.2], expected_hz=-10.0)
        with self.assertRaises(ValueError):
            verify_audio_probe([0.1, 0.2], hz_tol=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
