"""Registration and original assertions of the six-model SSIS #246 wave."""
import math, unittest

from ssislib.exam_science_catalog import EXAM_REFERENCE_CATALOG, solve_exam_reference
from ssislib.exam_science_wave_induced_loop_jeans import MODELS


class InducedLoopJeansWaveTests(unittest.TestCase):
    def test_wave_registration(self):
        self.assertEqual(len(MODELS), 6)
        self.assertGreaterEqual(len(EXAM_REFERENCE_CATALOG), 110)
        for key, model in MODELS.items():
            with self.subTest(key=key):
                self.assertIs(EXAM_REFERENCE_CATALOG[key], model)
                self.assertTrue(all(math.isfinite(x) for x in solve_exam_reference(key).values()))

    def test_wave_models(self):
        loop = solve_exam_reference("induced_loop_entry")
        self.assertLess(float(loop["speed_mps"]), 4.0)
        self.assertGreater(float(loop["joule_heat_j"]), 0.0)
        gwp = solve_exam_reference("gaussian_wavepacket_spread")
        self.assertGreater(float(gwp["position_width_m"]), 1.0e-9)
        self.assertGreater(float(gwp["uncertainty_product_j_s"]), 5.0e-35)
        diff = solve_exam_reference("einstein_smoluchowski_diffusion")
        self.assertGreater(float(diff["diffusion_coeff_m2_s"]), 0.0)
        self.assertGreater(float(diff["msd_m2"]), 0.0)
        ic50 = solve_exam_reference("cheng_prusoff_ic50")
        self.assertAlmostEqual(float(ic50["ic50_nm"]), 30.0, places=9)
        self.assertAlmostEqual(float(ic50["relative_activity"]), 0.5, places=9)
        guy = solve_exam_reference("guyton_cardiac_equilibrium")
        self.assertGreater(float(guy["equilibrium_cardiac_output_l_min"]), 3.0)
        self.assertLess(float(guy["equilibrium_pra_mmhg"]), 7.0)
        jeans = solve_exam_reference("jeans_atmospheric_escape")
        self.assertGreater(float(jeans["escape_speed_mps"]), 10000.0)
        self.assertGreater(float(jeans["jeans_parameter"]), 10.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("induced_loop_entry", resistance_ohm=0.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("jeans_atmospheric_escape", exobase_temp_k=0.0)



if __name__ == "__main__":
    unittest.main()
