import unittest

from ssislib.exam_science_catalog import solve_exam_reference


class ThomsonSeebeckWaveReferenceTests(unittest.TestCase):
    def test_wave_models_registered_and_accurate(self):
        th = solve_exam_reference("thomson_em_deflection", e_field_v_m=2.0e4, b_field_t=1.0e-3)
        self.assertAlmostEqual(th["selected_speed_mps"], 2.0e7, places=6)
        self.assertGreater(th["cyclotron_radius_m"], 0.1)

        ra = solve_exam_reference("raoult_binary_vle", liquid_x_a=0.4, p_star_a_kpa=80.0, p_star_b_kpa=20.0)
        self.assertAlmostEqual(ra["total_pressure_kpa"], 44.0, places=12)
        self.assertAlmostEqual(ra["vapor_y_a"], 32.0 / 44.0, places=12)

        ch = solve_exam_reference("chevron_protein_folding", denaturant_m=0.0)
        self.assertLess(ch["delta_g_fold_j_mol"], 0.0)
        self.assertGreater(ch["midpoint_denaturant_m"], 0.0)

        hh = solve_exam_reference("hodgkin_potassium_gate", alpha_n_per_ms=0.3, beta_n_per_ms=0.1)
        self.assertAlmostEqual(hh["n_steady"], 0.75, places=12)
        self.assertAlmostEqual(hh["open_probability"], 0.75 ** 4, places=12)

        gw = solve_exam_reference("gravity_wave_dispersion", wavelength_m=100.0)
        self.assertAlmostEqual(gw["group_speed_mps"], 0.5 * gw["phase_speed_mps"], places=12)

        sb = solve_exam_reference("seebeck_thermoelectric_generator", internal_resistance_ohm=2.0, load_resistance_ohm=2.0)
        self.assertAlmostEqual(sb["load_power_w"], sb["max_matched_power_w"], places=12)

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("thomson_em_deflection", {"b_field_t": 0.0}),
            ("raoult_binary_vle", {"liquid_x_a": 1.2}),
            ("chevron_protein_folding", {"temperature_k": 0.0}),
            ("hodgkin_potassium_gate", {"alpha_n_per_ms": 0.0, "beta_n_per_ms": 0.0}),
            ("gravity_wave_dispersion", {"wavelength_m": 0.0}),
            ("seebeck_thermoelectric_generator", {"internal_resistance_ohm": 0.0}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
