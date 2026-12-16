import math
import unittest

from ssislib.exam_science_catalog import solve_exam_reference


class WienCantileverWaveReferenceTests(unittest.TestCase):
    def test_wave_models_registered_and_accurate(self):
        wb = solve_exam_reference("wien_bridge_oscillator", omega_rad_s=1000.0, resistance_ohm=1000.0, capacitance_f=1.0e-6)
        self.assertAlmostEqual(wb["transfer_gain"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(wb["phase_rad"], 0.0, places=12)

        dg = solve_exam_reference("davisson_germer_diffraction", accelerating_voltage_v=54.0)
        self.assertAlmostEqual(dg["de_broglie_wavelength_m"], 1.6687e-10, places=13)
        self.assertGreater(dg["diffraction_angle_deg"], 45.0)

        fhn = solve_exam_reference("fitzhugh_nagumo_excitability", v_state=0.0, w_state=0.0, ext_current=0.5)
        self.assertAlmostEqual(fhn["dv_dt"], 0.5, places=12)

        chem = solve_exam_reference("chemiosmotic_proton_motive", membrane_potential_mv=150.0, delta_ph=1.0)
        self.assertGreater(chem["proton_motive_force_mv"], 200.0)
        self.assertLess(chem["delta_g_h_kj_mol"], -19.0)

        gr = solve_exam_reference("gutenberg_richter_seismicity", magnitude_m=6.0, a_value=5.0, b_value=1.0)
        self.assertAlmostEqual(gr["log10_cumulative_count"], -1.0, places=12)
        self.assertAlmostEqual(gr["log10_radiated_energy_j"], 13.8, places=12)

        beam = solve_exam_reference("cantilever_beam_bending", x_m=2.0, length_m=2.0, end_load_n=100.0, flexural_rigidity_nm2=2000.0)
        self.assertAlmostEqual(beam["deflection_m"], beam["tip_deflection_m"], places=12)
        self.assertAlmostEqual(beam["bending_moment_nm"], 0.0, places=12)
        self.assertAlmostEqual(beam["strain_energy_j"], 0.5 * 100.0 * beam["tip_deflection_m"], places=12)

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("wien_bridge_oscillator", {"omega_rad_s": 0.0}),
            ("davisson_germer_diffraction", {"accelerating_voltage_v": 1.0, "lattice_spacing_m": 1.0e-10}),
            ("fitzhugh_nagumo_excitability", {"epsilon": 0.0}),
            ("chemiosmotic_proton_motive", {"temperature_k": 0.0}),
            ("gutenberg_richter_seismicity", {"b_value": 0.0}),
            ("cantilever_beam_bending", {"x_m": 3.0, "length_m": 2.0}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
