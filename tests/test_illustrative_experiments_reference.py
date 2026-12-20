"""Acceptance of labeled five-experiment references and falling-chain reuse."""

import math
import unittest

from ssislib.afir_linear_bias_reference import double_well_model_energy
from ssislib.falling_chain_reference import falling_chain_scale
from ssislib.illustrative_experiments_reference import (
    VIDEO_FALLING_SCALE_LABEL,
    VIDEO_REST_SCALE_LABEL,
    delayed_snap_bistable_model,
    falling_chain_video_reference,
    returning_wave_split_model,
    video_five_experiments_display_facts,
)


class IllustrativeExperimentsReferenceTests(unittest.TestCase):
    def test_display_facts_do_not_invent_unprinted_measurements(self):
        facts = video_five_experiments_display_facts()
        self.assertFalse(facts["animation_is_measurement"])
        waves = facts["waves_that_return"]
        self.assertFalse(waves["wave_speed_printed"])
        self.assertFalse(waves["dispersion_law_printed"])
        crystal = facts["lifting_crystal"]
        self.assertFalse(crystal["crystallization_kinetics_invented"])
        tear = facts["wavy_tear"]
        self.assertFalse(tear["fracture_wavelength_invented"])
        chain = facts["falling_chain"]
        self.assertTrue(chain["x_over_L_equals_y_over_L"])
        self.assertEqual(chain["verified_falling_scale_label_mg"], 1.59)
        self.assertEqual(chain["verified_rest_scale_label_mg"], 1.00)
        self.assertFalse(chain["other_scale_readings_registered"])
        snap = facts["delayed_snap"]
        self.assertFalse(snap["energy_printed"])
        self.assertFalse(snap["delay_time_printed"])

    def test_falling_chain_reuses_existing_api_and_matches_verified_labels(self):
        t_end = math.sqrt(2.0 / 9.80665)
        reused = falling_chain_scale(t_end, mass_kg=1.0, length_m=1.0)
        video = falling_chain_video_reference(t_end, mass_kg=1.0, length_m=1.0)
        self.assertEqual(video["scale_mass_kg"], reused["scale_mass_kg"])
        self.assertAlmostEqual(float(video["fallen_length_fraction"]), 1.0, places=12)
        self.assertAlmostEqual(float(video["video_force_n"]), 3.0 * 9.80665, places=12)
        rest = falling_chain_video_reference(t_end + 0.1, mass_kg=1.0, length_m=1.0)
        self.assertFalse(rest["falling"])
        self.assertAlmostEqual(float(rest["scale_mass_kg"]), VIDEO_REST_SCALE_LABEL, places=12)
        # 1.59 Mg is a verified display label, not a registered extra API tick.
        self.assertEqual(VIDEO_FALLING_SCALE_LABEL, 1.59)
        implied_fraction = VIDEO_FALLING_SCALE_LABEL / 3.0
        self.assertAlmostEqual(implied_fraction, 0.53, places=12)

    def test_returning_wave_model_is_labeled_and_not_a_dispersion_law(self):
        model = returning_wave_split_model(
            2.0, 1.0, wave_speed=2.0, jolt_time_s=0.5, reflection_fraction=0.4
        )
        self.assertTrue(model["labeled_model"])
        self.assertFalse(model["video_measurement"])
        self.assertFalse(model["dispersion_law_claimed"])
        self.assertTrue(model["on_outgoing_front"])
        self.assertTrue(model["returning"])
        self.assertAlmostEqual(float(model["returning_radius"]), 1.0, places=15)

    def test_delayed_snap_reuses_double_well_energy(self):
        snap = delayed_snap_bistable_model(1.0)
        self.assertTrue(snap["labeled_model"])
        self.assertEqual(snap["energy"], double_well_model_energy(1.0))
        self.assertEqual(snap["energy_at_relaxing_well"], 0.0)
        self.assertEqual(snap["energy_at_released_well"], 0.0)
        self.assertEqual(snap["energy_at_barrier"], 1.0)
        released = delayed_snap_bistable_model(-1.0)
        self.assertEqual(released["well"], "released_well")

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            falling_chain_video_reference(-0.1)
        with self.assertRaises(ValueError):
            returning_wave_split_model(
                1.0, 1.0, wave_speed=0.0, jolt_time_s=0.0, reflection_fraction=0.5
            )
        with self.assertRaises(ValueError):
            returning_wave_split_model(
                1.0, 1.0, wave_speed=1.0, jolt_time_s=0.0, reflection_fraction=1.5
            )
        with self.assertRaises(ValueError):
            delayed_snap_bistable_model(0.0, barrier_height=0.0)


if __name__ == "__main__":
    unittest.main()
