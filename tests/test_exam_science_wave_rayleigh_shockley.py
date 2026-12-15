import math
import unittest

from ssislib.exam_science_catalog import solve_exam_reference


class RayleighShockleyWaveReferenceTests(unittest.TestCase):
    def test_wave_models_registered_and_accurate(self):
        blue = solve_exam_reference("rayleigh_scattering_extinction", wavelength_m=4.5e-7)
        red = solve_exam_reference("rayleigh_scattering_extinction", wavelength_m=6.5e-7)
        self.assertGreater(blue["optical_depth"], red["optical_depth"])
        self.assertLess(blue["transmittance"], red["transmittance"])

        pend = solve_exam_reference("physical_pendulum_steiner", pivot_distance_m=0.25, mass_kg=2.0, i_cm_kg_m2=0.125)
        self.assertAlmostEqual(pend["optimal_pivot_m"], 0.25, places=12)
        self.assertAlmostEqual(pend["period_s"], pend["min_period_s"], places=12)

        lh = solve_exam_reference("langmuir_hinshelwood_catalysis", pressure_a_pa=4.0, pressure_b_pa=1.0)
        self.assertAlmostEqual(lh["optimal_pressure_a_pa"], 4.0, places=12)
        self.assertAlmostEqual(lh["coverage_a"] + lh["coverage_b"] + lh["vacant_fraction"], 1.0, places=12)

        st_art = solve_exam_reference("starling_capillary_filtration", axial_fraction=0.0)
        st_ven = solve_exam_reference("starling_capillary_filtration", axial_fraction=1.0)
        self.assertGreater(st_art["net_filtration_pressure_mmhg"], 0.0)
        self.assertLess(st_ven["net_filtration_pressure_mmhg"], 0.0)

        dup = solve_exam_reference("dupuit_unconfined_aquifer", x_m=50.0, head_left_m=10.0, head_right_m=4.0)
        self.assertAlmostEqual(dup["water_table_head_m"], math.sqrt(58.0), places=12)
        self.assertGreater(dup["unit_discharge_m2_s"], 0.0)

        sh = solve_exam_reference("shockley_diode_iv", bias_voltage_v=0.65)
        self.assertGreater(sh["diode_current_a"], 0.0)
        self.assertGreater(sh["dynamic_resistance_ohm"], 0.0)

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("rayleigh_scattering_extinction", {"wavelength_m": 0.0}),
            ("physical_pendulum_steiner", {"pivot_distance_m": 0.0}),
            ("langmuir_hinshelwood_catalysis", {"pressure_a_pa": -1.0}),
            ("starling_capillary_filtration", {"axial_fraction": 1.2}),
            ("dupuit_unconfined_aquifer", {"x_m": 150.0, "length_m": 100.0}),
            ("shockley_diode_iv", {"temperature_k": 0.0}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
