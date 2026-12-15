import math
import unittest

from ssislib.exam_science_catalog import solve_exam_reference


class ZeemanKleiberWaveReferenceTests(unittest.TestCase):
    def test_wave_models_registered_and_accurate(self):
        ze = solve_exam_reference("zeeman_spectral_splitting", b_field_t=2.0, magnetic_quantum_ml=1)
        self.assertAlmostEqual(ze["delta_energy_j"], 2.0 * ze["bohr_magneton_j_t"], places=30)
        self.assertLess(ze["delta_wavelength_m"], 0.0)

        qd = solve_exam_reference("quadratic_drag_fall", time_s=2.0)
        self.assertGreater(qd["speed_mps"], 0.0)
        self.assertLess(qd["speed_mps"], qd["terminal_speed_mps"])

        gk_eq = solve_exam_reference("goldbeter_koshland_switch", v1_rate=1.0, v2_rate=1.0, k1_norm=0.05, k2_norm=0.05)
        self.assertAlmostEqual(gk_eq["steady_state_w"], 0.5, places=12)
        gk_hi = solve_exam_reference("goldbeter_koshland_switch", v1_rate=1.2, v2_rate=1.0, k1_norm=0.05, k2_norm=0.05)
        self.assertGreater(gk_hi["steady_state_w"], 0.8)

        alv = solve_exam_reference("alveolar_ventilation_equation", alveolar_ventilation_l_min=4.2, co2_production_l_min=0.2)
        self.assertAlmostEqual(alv["alveolar_pco2_mmhg"], 863.0 * 0.2 / 4.2, places=9)
        self.assertGreater(alv["alveolar_po2_mmhg"], 95.0)

        rbsr = solve_exam_reference("rb_sr_isochron_dating", age_years=1.0e9)
        self.assertAlmostEqual(rbsr["recovered_age_years"], 1.0e9, places=1)
        self.assertGreater(rbsr["sr87_sr86_ratio"], 0.704)

        kl1 = solve_exam_reference("kleiber_metabolic_scaling", body_mass_kg=1.0)
        kl16 = solve_exam_reference("kleiber_metabolic_scaling", body_mass_kg=16.0)
        self.assertAlmostEqual(kl16["basal_metabolic_rate_w"] / kl1["basal_metabolic_rate_w"], 8.0, places=9)
        self.assertAlmostEqual(kl16["lifetime_heartbeats"], kl1["lifetime_heartbeats"], places=3)

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("zeeman_spectral_splitting", {"b_field_t": -1.0}),
            ("quadratic_drag_fall", {"mass_kg": 0.0}),
            ("goldbeter_koshland_switch", {"v2_rate": 0.0}),
            ("alveolar_ventilation_equation", {"inspired_o2_fraction": 1.2}),
            ("rb_sr_isochron_dating", {"decay_constant_per_yr": 0.0}),
            ("kleiber_metabolic_scaling", {"body_mass_kg": 0.0}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
