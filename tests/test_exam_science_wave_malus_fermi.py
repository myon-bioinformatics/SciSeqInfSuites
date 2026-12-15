import unittest

from ssislib.exam_science_catalog import solve_exam_reference


class MalusFermiWaveReferenceTests(unittest.TestCase):
    def test_wave_models_registered_and_accurate(self):
        malus2 = solve_exam_reference("malus_polarizer_stack", total_angle_deg=90.0, num_polarizers=2)
        self.assertAlmostEqual(malus2["transmittance"], 0.25, places=12)
        malus10 = solve_exam_reference("malus_polarizer_stack", total_angle_deg=90.0, num_polarizers=10)
        self.assertGreater(malus10["transmittance"], malus2["transmittance"])

        diel = solve_exam_reference("dielectric_capacitor_insertion", insertion_depth_m=0.05, plate_length_m=0.1)
        self.assertAlmostEqual(diel["capacitance_f"], 2.5e-10, places=20)
        self.assertGreater(diel["pulling_force_n"], 0.0)

        sc = solve_exam_reference("scatchard_bivalent_binding", free_ligand_nm=10.0, kd_nm=10.0)
        self.assertAlmostEqual(sc["fractional_saturation"], 0.5, places=12)
        self.assertAlmostEqual(sc["bound_ligand_nm"] / 10.0, sc["scatchard_ratio"], places=12)

        hh = solve_exam_reference("henderson_bicarbonate_buffer", bicarbonate_mm=24.0, pco2_mmhg=40.0)
        self.assertAlmostEqual(hh["ph"], 7.401029995663981, places=9)

        tw = solve_exam_reference("thermal_wind_shear", altitude_m=5000.0, latitude_deg=45.0)
        self.assertGreater(tw["zonal_wind_mps"], 5.0)

        fd = solve_exam_reference("fermi_dirac_occupation", energy_ev=0.0, fermi_ev=0.0)
        self.assertAlmostEqual(fd["occupation_probability"], 0.5, places=12)

    def test_wave_negative_inputs_raise_value_error(self):
        for sys_id, kwargs in (
            ("malus_polarizer_stack", {"num_polarizers": 0}),
            ("dielectric_capacitor_insertion", {"insertion_depth_m": 0.2, "plate_length_m": 0.1}),
            ("scatchard_bivalent_binding", {"sites_n": 0}),
            ("henderson_bicarbonate_buffer", {"pco2_mmhg": 0.0}),
            ("thermal_wind_shear", {"latitude_deg": 0.0}),
            ("fermi_dirac_occupation", {"temperature_k": 0.0}),
        ):
            with self.subTest(sys_id=sys_id, kwargs=kwargs), self.assertRaises(ValueError):
                solve_exam_reference(sys_id, **kwargs)


if __name__ == "__main__":
    unittest.main()
