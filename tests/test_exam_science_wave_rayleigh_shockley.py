import math
import unittest
from decimal import Decimal, localcontext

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

    def test_shockley_reverse_bias_against_decimal(self):
        with localcontext() as ctx:
            ctx.prec = 60
            vt = Decimal("1.380649e-23") * Decimal(300) / Decimal("1.602176634e-19")
            for v in (-2.0, -1.0, -0.2, 0.0, 0.5):
                with self.subTest(v=v):
                    row = solve_exam_reference("shockley_diode_iv", bias_voltage_v=v)
                    e = (Decimal(str(v)) / vt).exp()
                    expected = float(vt / (Decimal("1e-12") * e))
                    self.assertTrue(math.isclose(row["dynamic_resistance_ohm"], expected, rel_tol=1e-12))
                    current = float(Decimal("1e-12") * (e - 1))
                    self.assertTrue(math.isclose(row["diode_current_a"], current, rel_tol=1e-12))
                    self.assertTrue(math.isclose(row["power_dissipation_w"], current * v, rel_tol=1e-12))

    def test_shockley_unrepresentable_outputs_rejected(self):
        for kwargs in ({"bias_voltage_v": -100.0}, {"bias_voltage_v": -18.0},
                       {"temperature_k": 1e-320}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "representable range"):
                solve_exam_reference("shockley_diode_iv", **kwargs)

    def test_starling_zero_filtration_domain(self):
        # Use an exactly representable oncotic pull of 22 mmHg.
        for pa, pv, fraction, everywhere, outside in (
            (35.0, 35.0, None, 0.0, 0.0),
            (22.0, 22.0, None, 1.0, 0.0),
            (35.0, 15.0, 0.65, 0.0, 0.0),
            (22.0, 15.0, 0.0, 0.0, 0.0),
            (35.0, 22.0, 1.0, 0.0, 0.0),
            (35.0, 30.0, None, 0.0, 1.0),
            (20.0, 15.0, None, 0.0, 1.0),
        ):
            with self.subTest(pa=pa, pv=pv):
                params = dict(pc_arteriolar_mmhg=pa, pc_venular_mmhg=pv, reflection_sigma=1.0)
                row = solve_exam_reference("starling_capillary_filtration", **params)
                self.assertEqual(row["zero_filtration_fraction_defined"], float(fraction is not None))
                self.assertEqual(row["zero_filtration_everywhere"], everywhere)
                self.assertEqual(row["zero_filtration_root_outside_domain"], outside)
                if fraction is None:
                    self.assertNotIn("zero_filtration_fraction", row)
                else:
                    self.assertAlmostEqual(row["zero_filtration_fraction"], fraction)
                    root = solve_exam_reference("starling_capillary_filtration", axial_fraction=fraction, **params)
                    self.assertAlmostEqual(root["net_filtration_pressure_mmhg"], 0.0)
        row = solve_exam_reference("starling_capillary_filtration", pc_venular_mmhg=35.0)
        self.assertAlmostEqual(row["net_filtration_pressure_mmhg"], 15.2)
        self.assertNotIn("zero_filtration_fraction", row)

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
