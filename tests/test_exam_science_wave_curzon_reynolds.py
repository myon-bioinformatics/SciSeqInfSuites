import math
import unittest

from ssislib.exam_science_catalog import solve_exam_reference


class CurzonReynoldsWaveReferenceTests(unittest.TestCase):
    def test_wave_models_registered_and_accurate(self):
        ca = solve_exam_reference("curzon_ahlborn_engine", t_hot_k=900.0, t_cold_k=300.0)
        self.assertLess(ca["curzon_ahlborn_efficiency"], ca["carnot_efficiency"])
        self.assertAlmostEqual(ca["curzon_ahlborn_efficiency"], 1.0 - math.sqrt(1.0 / 3.0), places=12)

        bet = solve_exam_reference("betatron_acceleration_condition", orbit_b_t=0.4)
        self.assertAlmostEqual(bet["required_avg_b_t"], 0.8, places=12)
        self.assertGreater(bet["accelerating_force_n"], 0.0)

        # The existing two-stage model owns the mean and noise contract.
        expression = solve_exam_reference("central_dogma_expression", translation_rate_per_s=0.2)
        self.assertEqual(expression["mrna_steady_state"], 25.0)
        self.assertEqual(expression["protein_steady_state"], 10000.0)
        self.assertAlmostEqual(expression["protein_fano_factor"], 81.0)

        ren_low = solve_exam_reference("renal_clearance_extraction", plasma_glucose_mg_ml=1.0)
        self.assertEqual(ren_low["excreted_mg_min"], 0.0)
        ren_hi = solve_exam_reference("renal_clearance_extraction", plasma_glucose_mg_ml=4.0)
        self.assertAlmostEqual(ren_hi["excreted_mg_min"], 125.0, places=9)

        bv = solve_exam_reference("brunt_vaisala_buoyancy")
        self.assertGreater(bv["n_squared_per_s2"], 0.0)
        self.assertGreater(bv["buoyancy_period_s"], 100.0)

        rey = solve_exam_reference("reynolds_pipe_regime", velocity_mps=0.05)
        self.assertEqual(rey["is_laminar"], 1.0)
        self.assertAlmostEqual(rey["darcy_friction_factor"], 64.0 / rey["reynolds_number"], places=12)

    def test_positive_power_at_adjacent_temperatures(self):
        hot = math.nextafter(300.0, math.inf)
        result = solve_exam_reference("curzon_ahlborn_engine", t_hot_k=hot)
        # First-order efficiency and leading quadratic power at the cold limit.
        delta = hot - 300.0
        self.assertAlmostEqual(result["curzon_ahlborn_efficiency"] / (delta / 600.0), 1.0)
        self.assertAlmostEqual(result["max_power_w"] / (100.0 * delta ** 2 / 4800.0), 1.0)
        self.assertLess(result["curzon_ahlborn_efficiency"], result["carnot_efficiency"])

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("curzon_ahlborn_engine", {"t_hot_k": 300.0, "t_cold_k": 300.0}),
            ("betatron_acceleration_condition", {"orbit_radius_m": 0.0}),
            ("central_dogma_expression", {"mrna_decay_per_s": 0.0}),
            ("renal_clearance_extraction", {"plasma_glucose_mg_ml": 0.0}),
            ("brunt_vaisala_buoyancy", {"lapse_rate_dt_dz_k_m": -0.02}),
            ("reynolds_pipe_regime", {"velocity_mps": 0.0}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
