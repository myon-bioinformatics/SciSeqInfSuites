import math
import unittest

from ssislib.exam_science_catalog import solve_exam_reference


class DopplerEinsteinWaveReferenceTests(unittest.TestCase):
    def test_wave_models_registered_and_accurate(self):
        dop = solve_exam_reference("relativistic_doppler_redshift", beta=0.6, rest_wavelength_m=5.0e-7)
        self.assertAlmostEqual(dop["doppler_factor"], 2.0, places=12)
        self.assertAlmostEqual(dop["redshift_z"], 1.0, places=12)
        self.assertAlmostEqual(dop["energy_ratio"], 0.5, places=12)

        tit_half = solve_exam_reference("acid_base_titration_curve", base_volume_l=0.0125)
        self.assertAlmostEqual(tit_half["titration_fraction"], 0.5, places=12)
        self.assertAlmostEqual(tit_half["ph"], 4.756, places=2)
        tit_eq = solve_exam_reference("acid_base_titration_curve", base_volume_l=0.025)
        self.assertGreater(tit_eq["ph"], 8.0)

        ld = solve_exam_reference("luria_delbruck_fluctuation", mutation_rate=2.0e-8, final_cells=1.0e8)
        self.assertAlmostEqual(ld["expected_mutation_events"], 2.0, places=12)
        self.assertAlmostEqual(ld["p0_zero_fraction"], math.exp(-2.0), places=12)
        self.assertGreater(ld["fano_lower_bound"], 1.0)

        hill = solve_exam_reference("hill_muscle_contraction", load_force_n=0.0)
        self.assertAlmostEqual(hill["contraction_velocity_mps"], hill["max_unloaded_velocity_mps"], places=12)
        self.assertGreater(hill["max_power_w"], 0.0)

        eyr = solve_exam_reference("eyring_transition_state", temperature_k=310.15)
        self.assertGreater(eyr["rate_constant_per_s"], 0.0)
        self.assertGreater(eyr["half_life_s"], 0.0)

        ein = solve_exam_reference("einstein_solid_heat_capacity", temperature_k=3000.0, einstein_temp_k=240.0)
        self.assertGreater(ein["dulong_petit_fraction"], 0.99)
        self.assertLessEqual(ein["heat_capacity_j_k"], ein["dulong_petit_limit_j_k"])

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("relativistic_doppler_redshift", {"beta": 1.0}),
            ("acid_base_titration_curve", {"base_volume_l": -0.01}),
            ("luria_delbruck_fluctuation", {"mutation_rate": 1.0}),
            ("hill_muscle_contraction", {"load_force_n": 150.0, "max_isometric_force_n": 100.0}),
            ("eyring_transition_state", {"transmission_kappa": 1.5}),
            ("einstein_solid_heat_capacity", {"temperature_k": 0.0}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
