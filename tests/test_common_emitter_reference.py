"""Scientific acceptance of common-emitter midband gain closed form."""

import unittest

from ssislib.common_emitter_reference import common_emitter_midband_gain


class CommonEmitterReferenceTests(unittest.TestCase):
    def test_midband_gain_formula(self) -> None:
        res = common_emitter_midband_gain(
            i_c_a=1.0e-3, r_c_ohm=4000.0, r_l_ohm=4000.0, v_thermal_v=0.026
        )
        self.assertAlmostEqual(res["g_m_s"], 1.0e-3 / 0.026, places=12)
        self.assertAlmostEqual(res["r_ac_ohm"], 2000.0, places=12)
        self.assertAlmostEqual(res["a_v"], -(1.0e-3 / 0.026) * 2000.0, places=10)
        self.assertLess(res["a_v"], 0.0)

    def test_invalid_domains(self) -> None:
        with self.assertRaises(ValueError):
            common_emitter_midband_gain(i_c_a=0.0)
        with self.assertRaises(ValueError):
            common_emitter_midband_gain(r_l_ohm=-1.0)


if __name__ == "__main__":
    unittest.main()
