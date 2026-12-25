"""Scientific acceptance of pure-tone cancellation closed forms."""

from __future__ import annotations

import math, unittest

from ssislib.sound_speed_reference import sound_speed_from_molar_mass
from ssislib.tone_cancellation_reference import (
    ideal_cancellation_reference,
    pure_tone_pressure,
    tone_pair_reference,
)
from ssislib.wave_relation_reference import wave_wavelength


class ToneCancellationReferenceTests(unittest.TestCase):
    def test_half_period_cancels_and_reuses_wave_speed(self) -> None:
        time_s = 0.0003
        row = tone_pair_reference(time_s)
        self.assertAlmostEqual(row["first_pa"], pure_tone_pressure(time_s), places=12)
        self.assertAlmostEqual(row["second_pa"], -row["first_pa"], places=12)
        self.assertAlmostEqual(row["sum_pa"], 0.0, places=12)
        speed = sound_speed_from_molar_mass(1.4, 293.15, 0.02897)
        self.assertAlmostEqual(row["sound_speed_mps"], speed, places=12)
        self.assertAlmostEqual(row["wavelength_m"], wave_wavelength(speed, 440.0), places=12)
        self.assertAlmostEqual(row["period_s"], 1.0 / 440.0, places=12)

    def test_ideal_cancellation_residual_is_zero(self) -> None:
        row = ideal_cancellation_reference(0.0007, amplitude_pa=0.4)
        self.assertAlmostEqual(row["inverse_pa"], -row["external_pa"], places=12)
        self.assertAlmostEqual(row["residual_pa"], 0.0, places=12)

    def test_quarter_period_does_not_cancel(self) -> None:
        row = tone_pair_reference(0.0, phase_shift_rad=math.pi / 2.0)
        self.assertAlmostEqual(row["first_pa"], 0.0, places=12)
        self.assertAlmostEqual(row["second_pa"], 1.0, places=12)
        self.assertAlmostEqual(row["sum_pa"], 1.0, places=12)

    def test_half_period_identity_survives_large_phase(self) -> None:
        for time_s in (-1e16, 0.0003, 1e16):
            for shift in (math.pi, -math.pi, 3 * math.pi):
                with self.subTest(time_s=time_s, shift=shift):
                    row = tone_pair_reference(time_s, phase_shift_rad=shift)
                    self.assertEqual(row["second_pa"], -row["first_pa"])
                    self.assertEqual(row["sum_pa"], 0.0)
            self.assertEqual(ideal_cancellation_reference(time_s)["residual_pa"], 0.0)
        self.assertEqual(tone_pair_reference(0.0003, amplitude_pa=0.0)["sum_pa"], 0.0)

    def test_negative_amplitude_and_overflow_are_not_valid_pressures(self) -> None:
        with self.assertRaises(ValueError):
            pure_tone_pressure(0.0003, amplitude_pa=-1.0)
        with self.assertRaises(ValueError):
            tone_pair_reference(1.0 / (4 * 440), amplitude_pa=1e308, phase_shift_rad=0.0)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            pure_tone_pressure(0.0, frequency_hz=0.0)
        with self.assertRaises(ValueError):
            pure_tone_pressure(math.inf)
        with self.assertRaises(ValueError):
            tone_pair_reference(frequency_hz=-440.0)


if __name__ == "__main__":
    unittest.main()
